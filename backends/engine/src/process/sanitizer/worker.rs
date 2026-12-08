//! The colocated sanitizer worker process (`hlse engine --sanitizer`).
//!
//! Key architectural invariants:
//! - Independent non-MPS child process with zero-copy read-only shared `WeightStore`.
//! - Every GPU allocation and measured NVML footprint is booked authoritatively in Storage
//!   Server's `DeviceStorage` (`Item::Sanitizer`, enforced against `OutsideBound` via
//!   `sanitizer_config.memory_limit` and whole-GPU `DeviceBound`; zero headroom, zero floor,
//!   zero estimation).
//! - Consumes ONLY real captured traffic batches from `ReplayBuffer` (`ReplayBatch` ->
//!   [`CalibratedPlan`]: prefix reconstruction, captured step, `D = 4` teacher-forced follow-up
//!   decode, and matched-sample `B/2 + B/2` half-batch self-calibration).
//! - Keeps Gen 0 [`GoldenRef`] permanently pinned for the life of the epoch (never overwritten on
//!   intermediate generation commits; intermediate candidate modules are released via
//!   `release_unused()`; weight/format epoch changes rebuild `GoldenRef`).
//! - Fills `PoisonPool` with `0x7FC0_0000` NaN before every replay (never zero-fill) and checks
//!   all bystander guard blocks byte-for-byte after every candidate replay.
//! - Evaluates matched-sample `B/2` self-calibrated [`evaluate_gate`]; demotes per-operator
//!   `compare_operators` strictly to post-rejection offline diagnostics.
//! - Performs orderly userspace teardown on `Shutdown` (stream sync -> drop runners/caches ->
//!   parallel `member.release()` + `ncclCommDestroy` -> drop `WeightStore` -> `reclaim::flush()`
//!   -> release outside-quota ledger -> `PrimaryContext::reset_all()` -> clean `Ok(())` exit;
//!   never calls `libc::_exit(0)` on normal shutdown).

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::io::{Read, Write};
use std::net::TcpListener;
use std::os::fd::{FromRawFd, RawFd};
use std::os::unix::net::UnixStream;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, OnceLock};
use std::thread::{Scope, ScopedJoinHandle};
use std::time::{Duration, Instant};

use anyhow::{Context as _, Result, anyhow, bail};
use half::{bf16, f16};
use platform::{DeviceId, PinnedBuffer, Stream};
use proto::config::GraphOptions;
use serde::{Deserialize, Serialize};
use tensor::{DType, Tensor};

use crate::package::PackageModel;
use crate::parallel::Rendezvous;
use crate::process::topology::binding::Target;
use crate::process::topology::ranks::{
    Backing, FIRST_GENERATION, Keys, Loaded, LoadedRank, Meeting, ModelRunner, fewest_units,
    load_model_weights, load_ranks,
};
use crate::process::updates::generation::same_modules;
use crate::runner::buckets::{Bucket, Buckets};
use crate::runner::graphs::Graphs;
use crate::runner::step;
use crate::runner::{Forward, Runner as _};
use crate::storage::allocation::Storage;
use crate::storage::client::StorageClient;
use crate::storage::pool::{CacheLayout, CacheRegions, KvStorage, PageTable};
use crate::storage::weights::WeightStore;

use super::group::{Leader, Lost, Member, Peers};
use super::numeric_gate::{
    CalibrationBaseline, GateMetrics, GateTally, OperatorCheck, Verdict, agreement, evaluate_gate,
};
use super::poison::{
    POISON_WORD, PoisonLayout, PoisonTampering, build_poison_layout, poison_tables,
    verify_poison_slice,
};
use super::progress::{IntraStepPace, Progress, RankBarrier, Watch};
use super::published::{Identity, Publisher};
use super::replay::{
    BatchLimits, CalibratedPlan, ReplayBatch, ReplayPlan, ReplayShape, ReplayStep, StepOutputs,
    SuiteOutputs, batch_digest, candidate_buckets, is_verbatim_row_prefix, select_fitting_batch,
};
use super::{
    Role, SanitizerFrame, SanitizerRequest, SanitizerSpec, Succession, VerifyOutcome, read_frame,
    write_frame,
};

/// Hardware VMM granularity for sanitizer device allocations (2 MiB).
const SANITIZER_VMM_GRANULARITY: usize = 2 * 1024 * 1024;

/// Lowered OS scheduling priority (`nice`) for the colocated sanitizer process so host-side Wasm
/// loading, kernel cache lookups, and replay loops never preempt live serving engine threads.
const SANITIZER_PROCESS_NICE: libc::c_int = 10;

/// Closed-loop duty-cycle multiplier (`8 * dt` yield => `<= 11.1%` sanitizer GPU/driver duty
/// cycle, keeping `>= 88.9%` hardware time unobstructed for the live serving engine).
pub(super) const COLOCATED_DUTY_MULTIPLIER: u32 = 8;

/// Baseline host yield inserted between colocated sanitizer replay steps even before
/// `SanitizerPacer` escalates, giving the live serving engine unobstructed GPU decode windows.
pub(super) const COLOCATED_INTER_STEP_PAUSE: Duration = Duration::from_millis(15);

/// Minimum operator launches between intra-step stream drains when a multi-GPU collective boundary
/// is reached (`1` => drain at every collective boundary / ~1-layer granularity so slow candidate
/// kernels such as unfused `chunked-rms-norm` never monopolize the GPU).
pub(super) const COLOCATED_INTRA_STEP_COLLECTIVE_MIN_LAUNCHES: u32 = 1;

/// Hard ceiling on operator launches between intra-step stream drains (`8` launches, covering TP1
/// and non-collective forwards at ~1-layer granularity).
pub(super) const COLOCATED_INTRA_STEP_LAUNCH_STRIDE: u32 = 8;

/// Lower bound on the closed-loop intra-step yield sleep (`(8 * dt).clamp(min, max)`).
pub(super) const COLOCATED_INTRA_STEP_MIN_YIELD: Duration = Duration::from_millis(8);

/// Upper bound on the closed-loop intra-step yield sleep (`(8 * dt).clamp(min, max)`) so bounded
/// replay suites stay well within `sanitizer_config.timeout`.
pub(super) const COLOCATED_INTRA_STEP_MAX_YIELD: Duration = Duration::from_millis(200);

/// Upper bound on escalated minimum intra-step yield under `SanitizerPacer`.
pub(super) const COLOCATED_INTRA_STEP_ESCALATED_MIN_CAP: Duration = Duration::from_millis(32);

/// Resolves the effective inter-step yield pause for a colocated sanitizer run, preserving a
/// non-zero baseline while stacking any `SanitizerPacer` escalation on top.
pub(super) fn effective_inter_step_pause(extra: Duration) -> Duration {
    COLOCATED_INTER_STEP_PAUSE.max(extra)
}

/// Resolves the intra-step GPU pacing applied by [`Watch`] during colocated eager replay.
///
/// - On a single host (`multi_host == false`), `RankBarrier` aligns every rank in the collective
///   group before and after each yield, so closed-loop `(8 * dt).clamp(min_yield, 200ms)` reflects
///   pure local GPU work with `<= 11.1%` sanitizer duty cycle.
/// - Across multiple hosts (`multi_host == true`, `world_size > local_ranks`), `RankBarrier` only
///   aligns local ranks per host; feeding cross-host NCCL/MNNVL wait time into `8 * dt` creates a
///   positive-feedback anti-phase ping-pong that locks both hosts at `200ms` per collective
///   (`~90 * 200ms = 18s/step`). Instead, every host sleeps the exact same deterministic
///   `min_yield` (`8ms`, escalating up to `32ms` under `SanitizerPacer`) right after each
///   globally-synchronized collective completes, preserving the live serving breathing window with
///   zero cross-host feedback amplification.
pub(super) fn effective_intra_step_pace_for(extra: Duration, multi_host: bool) -> IntraStepPace {
    let min_yield = COLOCATED_INTRA_STEP_MIN_YIELD
        .saturating_add(extra / 8)
        .min(COLOCATED_INTRA_STEP_ESCALATED_MIN_CAP);
    if multi_host {
        IntraStepPace {
            collective_min_launches: COLOCATED_INTRA_STEP_COLLECTIVE_MIN_LAUNCHES,
            launch_stride: COLOCATED_INTRA_STEP_LAUNCH_STRIDE,
            duty_multiplier: 0,
            min_yield,
            max_yield: min_yield,
        }
    } else {
        IntraStepPace {
            collective_min_launches: COLOCATED_INTRA_STEP_COLLECTIVE_MIN_LAUNCHES,
            launch_stride: COLOCATED_INTRA_STEP_LAUNCH_STRIDE,
            duty_multiplier: COLOCATED_DUTY_MULTIPLIER,
            min_yield,
            max_yield: COLOCATED_INTRA_STEP_MAX_YIELD,
        }
    }
}

/// Resolves the closed-loop single-host intra-step GPU pacing applied by [`Watch`] during
/// colocated eager replay: sleeps `(8 * dt).clamp(min_yield, 200ms)` after draining each bounded
/// 1-layer chunk on the rank's least-priority stream.
pub(super) fn effective_intra_step_pace(extra: Duration) -> IntraStepPace {
    effective_intra_step_pace_for(extra, false)
}

type CublasLtCreateFn = unsafe extern "C" fn(*mut *mut std::ffi::c_void) -> i32;
type CublasLtDestroyFn = unsafe extern "C" fn(*mut std::ffi::c_void) -> i32;

/// Queries this process's exact GPU storage on `device` via NVML.
fn measure_nvml(device: DeviceId, phase: &str) -> Result<Option<u64>> {
    let nvml = match platform::Nvml::init() {
        Ok(nvml) => nvml,
        Err(_) => return Ok(None),
    };
    match nvml.process_storage(device) {
        Ok(measured) => Ok(Some(measured)),
        Err(platform::Error::ProcessNotFound { .. }) => Ok(None),
        Err(error) => Err(anyhow!(
            "measuring sanitizer GPU storage on {device} after `{phase}`: {error}"
        )),
    }
}

/// Authoritatively reserves `bytes` of outside-quota `Item::Sanitizer` storage on `device` in
/// Storage Server's `DeviceStorage` (enforcing `sanitizer_config.memory_limit` via `OutsideBound`
/// and whole-GPU room via `DeviceBound`).
fn reserve_outside(
    client: Option<&StorageClient>,
    device: DeviceId,
    bytes: u64,
    limit: u64,
) -> Result<()> {
    if let Some(client) = client {
        client.reserve_sanitizer(device, bytes, limit)?;
    }
    Ok(())
}

/// Process-local staggered module-load gate for the independent sanitizer child process.
///
/// Serializes per-module GPU loads (`cuModuleLoadData` / native library binds) across all local
/// sanitizer ranks and enforces a closed-loop cooldown outside all locks (`(dt * factor)` clamped
/// to `[min_yield, max_yield]`) so loading 70–140 modules across 4 GPUs never saturates the
/// NVIDIA RM driver lock beside the live serving engine.
struct StaggeredModulePacer {
    gate: Mutex<()>,
    next_allowed: Mutex<Option<Instant>>,
    factor: u32,
    min_yield: Duration,
    max_yield: Duration,
}

impl StaggeredModulePacer {
    const fn new(factor: u32, min_yield: Duration, max_yield: Duration) -> Self {
        Self {
            gate: Mutex::new(()),
            next_allowed: Mutex::new(None),
            factor,
            min_yield,
            max_yield,
        }
    }

    fn cooldown_for(&self, elapsed: Duration) -> Duration {
        elapsed
            .saturating_mul(self.factor)
            .clamp(self.min_yield, self.max_yield)
    }

    fn run<T>(&self, op: impl FnOnce() -> T) -> T {
        loop {
            let wait = service::lock(&self.next_allowed)
                .and_then(|deadline| deadline.checked_duration_since(Instant::now()));
            if let Some(remaining) = wait {
                std::thread::sleep(remaining);
                continue;
            }
            let gate = service::lock(&self.gate);
            let wait = service::lock(&self.next_allowed)
                .and_then(|deadline| deadline.checked_duration_since(Instant::now()));
            if let Some(remaining) = wait {
                drop(gate);
                std::thread::sleep(remaining);
                continue;
            }
            let began = Instant::now();
            let result = op();
            let cooldown = self.cooldown_for(began.elapsed());
            if !cooldown.is_zero() {
                *service::lock(&self.next_allowed) = Some(Instant::now() + cooldown);
            }
            drop(gate);
            return result;
        }
    }
}

/// Settles sanitizer NVML storage accounting once every N staggered GPU module loads (outside
/// [`StaggeredModulePacer`]'s timing window) instead of running two NVML ioctls per module load.
const SANITIZER_MODULE_SETTLE_STRIDE: usize = 24;

fn sanitizer_module_pacer() -> &'static StaggeredModulePacer {
    static PACER: OnceLock<StaggeredModulePacer> = OnceLock::new();
    PACER.get_or_init(|| {
        StaggeredModulePacer::new(4, Duration::from_millis(2), Duration::from_millis(20))
    })
}

/// Runs a per-device initialization closure one device at a time with closed-loop pacing between
/// consecutive devices so multi-GPU sanitizer cold startup does not hammer driver locks in
/// parallel across all colocated devices.
fn staggered_device_init<T, E>(
    devices: &[DeviceId],
    pace: IntraStepPace,
    mut init: impl FnMut(DeviceId) -> std::result::Result<T, E>,
) -> Vec<(DeviceId, std::result::Result<T, E>)> {
    let mut results = Vec::with_capacity(devices.len());
    for (idx, &device) in devices.iter().enumerate() {
        let began = Instant::now();
        let outcome = init(device);
        results.push((device, outcome));
        if idx + 1 < devices.len() {
            let delay = pace.yield_for(began.elapsed());
            if !delay.is_zero() {
                std::thread::sleep(delay);
            }
        }
    }
    results
}

/// Builds a deterministic round-robin `(rank_index, key)` schedule from per-rank module key sets.
///
/// Iterating key-major, rank-minor interleaves consecutive GPU loads across distinct devices so
/// each individual GPU gets `N×` cooldown between `cuModuleLoadData` calls when `N` local ranks
/// share keys, while still handling asymmetric per-rank key sets (e.g. pipeline or block splits).
fn staggered_load_schedule<K: Ord + Clone>(per_rank_keys: &[BTreeSet<K>]) -> Vec<(usize, K)> {
    let mut union = BTreeSet::new();
    for keys in per_rank_keys {
        union.extend(keys.iter().cloned());
    }
    let total: usize = per_rank_keys.iter().map(BTreeSet::len).sum();
    let mut schedule = Vec::with_capacity(total);
    for key in union {
        for (rank_idx, keys) in per_rank_keys.iter().enumerate() {
            if keys.contains(&key) {
                schedule.push((rank_idx, key.clone()));
            }
        }
    }
    schedule
}

/// Probes on pure CPU (`MetaWeights`) whether opening any local rank's weights launches GPU
/// kernels (`open_keys`).
///
/// Deduplicates runners with identical placed block sets so symmetric TP ranks probe only once.
/// Returns `Some(empty)` when `load_model_weights` launches no kernels (the universal fast path
/// for safetensors models, allowing `load_ranks` to run with `compiler: None` and defer 100% of
/// exact `rank.keys` module loading to [`load_golden_modules_staggered`]).
fn discover_open_keys(model_runners: &[ModelRunner]) -> Option<BTreeSet<builder::Key>> {
    let mut seen_blocks: HashSet<Vec<String>> = HashSet::new();
    let mut open_keys = Keys::default();
    for runner in model_runners {
        let blocks: Vec<String> = runner.placed_blocks().keys().cloned().collect();
        if !seen_blocks.insert(blocks) {
            continue;
        }
        let opening = ops::Context::meta(None);
        opening.set_kernels(Arc::new(crate::modules::kernels::generation(
            FIRST_GENERATION,
        )));
        opening.record_launches();
        let meta = {
            let _guard = opening.enter();
            runner.load_text(&weights::MetaWeights::new(), &runner.experts())
        }
        .ok()?;
        open_keys.extend(meta.open_keys().iter().cloned());
        open_keys.extend(
            opening
                .take_launches()
                .into_iter()
                .map(|(operator, key, ..)| (operator, key)),
        );
    }
    crate::modules::kernels::module_keys(&open_keys).ok()
}

/// Loads every golden module recorded in `loaded`'s exact `rank.keys` (discovered by
/// `load_ranks(..., Backing::Sanitizer { compiler: None })` over the real NCCL/symmetric
/// communicators) one `(module, device)` pair at a time under [`sanitizer_module_pacer`].
///
/// Host-stages all missing cubins/native libraries once before entering GPU loading, interleaves
/// consecutive loads round-robin across devices via [`staggered_load_schedule`], settles NVML
/// storage accounting periodically outside the pacer window, and binds each rank's `rank.kernels`.
fn load_golden_modules_staggered(
    compiler: &crate::modules::kernels::Compiler,
    loaded: &mut [LoadedRank],
) -> Result<()> {
    if loaded.is_empty() {
        return Ok(());
    }
    let began = Instant::now();
    let mut devices = Vec::with_capacity(loaded.len());
    let mut per_rank_keys = Vec::with_capacity(loaded.len());
    let mut all_keys = BTreeSet::new();
    for rank in loaded.iter() {
        let device = rank
            .model_runner
            .device()
            .context("a sanitizer rank serves no device")?;
        let keys = crate::modules::kernels::module_keys(&rank.keys)
            .context("reading the sanitizer rank's profiled module keys")?;
        all_keys.extend(keys.iter().cloned());
        devices.push(device);
        per_rank_keys.push(keys);
    }
    if all_keys.is_empty() {
        return Ok(());
    }

    // Compile and host-stage all missing cubins/native libraries once on CPU (coalesced across
    // ranks by `StageCache`) before touching any CUDA driver lock.
    compiler
        .prepare_load(devices[0], &all_keys)
        .context("staging the sanitizer ranks' golden kernels on host")?;

    let schedule = staggered_load_schedule(&per_rank_keys);
    let mut per_rank_modules: Vec<Vec<_>> = per_rank_keys
        .iter()
        .map(|keys| Vec::with_capacity(keys.len()))
        .collect();
    let mut gpu_loads = 0_usize;

    for (rank_idx, key) in schedule {
        let device = devices[rank_idx];
        let single = BTreeSet::from([key.clone()]);
        let prepared = compiler
            .prepare_load(device, &single)
            .with_context(|| format!("preparing sanitizer golden module {key}"))?;
        let modules = if prepared.needs_load() {
            gpu_loads += 1;
            let modules = sanitizer_module_pacer().run(|| -> Result<_> {
                compiler
                    .finish_load(prepared)
                    .with_context(|| format!("staggered loading sanitizer golden module {key}"))
            })?;
            if gpu_loads.is_multiple_of(SANITIZER_MODULE_SETTLE_STRIDE) {
                settle_sanitizer_devices(&devices);
            }
            modules
        } else {
            compiler
                .finish_load(prepared)
                .with_context(|| format!("reusing cached sanitizer golden module {key}"))?
        };
        per_rank_modules[rank_idx].extend(modules);
    }

    if gpu_loads > 0 {
        settle_sanitizer_devices(&devices);
    }

    for (rank, modules) in loaded.iter_mut().zip(per_rank_modules) {
        rank.kernels =
            Arc::new(crate::modules::kernels::generation(FIRST_GENERATION).with_modules(modules));
    }

    tracing::info!(
        ranks = loaded.len(),
        unique_keys = all_keys.len(),
        gpu_loads,
        elapsed_ms = began.elapsed().as_millis() as u64,
        "sanitizer loaded golden modules with single-module staggered pacing"
    );
    Ok(())
}

/// Fallback pre-loader for models whose weight opening (`load_text`) launches GPU kernels
/// (`!open_keys.is_empty()`), so `load_ranks` must run with `compiler: Some(&compiler)`.
///
/// Stages and pre-loads `open_keys` (plus single-host `Backing::Meta` keys when all deployment
/// ranks live on this host) into `compiler`'s image cache one `(module, device)` pair at a time
/// under [`sanitizer_module_pacer`] so `load_ranks` hits cached images instead of firing parallel
/// bulk `cuModuleLoadData` calls across all GPUs.
fn preload_open_key_modules_staggered(
    compiler: &crate::modules::kernels::Compiler,
    model_runners: &[ModelRunner],
    launch: &proto::config::EngineArgs,
    devices: &[DeviceId],
    open_keys: Option<BTreeSet<builder::Key>>,
) {
    if devices.is_empty() {
        return;
    }
    let began = Instant::now();
    let mut module_keys = open_keys.unwrap_or_default();
    if model_runners.len() == launch.world_size as usize
        && let Ok(meta_ranks) = load_ranks(
            model_runners.to_vec(),
            Backing::Meta {
                multiprocessors: platform::DeviceId::multiprocessors,
            },
            launch,
            Meeting::Local,
        )
    {
        for rank in &meta_ranks {
            if let Ok(keys) = crate::modules::kernels::module_keys(&rank.keys) {
                module_keys.extend(keys);
            }
        }
    }
    if module_keys.is_empty() {
        return;
    }
    if let Err(error) = compiler.prepare_load(devices[0], &module_keys) {
        tracing::info!(
            %error,
            "sanitizer staggered open-key host staging fell back to rank-local loading"
        );
        return;
    }

    let mut loaded_count = 0_usize;
    let mut hit_oom = false;
    'outer: for key in &module_keys {
        let single = BTreeSet::from([key.clone()]);
        for &device in devices {
            let Ok(prepared) = compiler.prepare_load(device, &single) else {
                break 'outer;
            };
            if !prepared.needs_load() {
                continue;
            }
            let load_result = sanitizer_module_pacer().run(|| -> Result<()> {
                let _ = compiler
                    .finish_load(prepared)
                    .with_context(|| format!("staggered pre-loading sanitizer module {key}"))?;
                Ok(())
            });
            match load_result {
                Ok(()) => {
                    loaded_count += 1;
                    if loaded_count.is_multiple_of(SANITIZER_MODULE_SETTLE_STRIDE) {
                        settle_sanitizer_devices(devices);
                    }
                }
                Err(error) => {
                    if error
                        .downcast_ref::<platform::Error>()
                        .is_some_and(platform::Error::is_out_of_memory)
                    {
                        hit_oom = true;
                    }
                    tracing::info!(
                        device = device.0,
                        %key,
                        hit_oom,
                        %error,
                        "sanitizer staggered pre-load stopped; deferring remainder to load_ranks"
                    );
                    break 'outer;
                }
            }
        }
    }

    if loaded_count > 0 {
        settle_sanitizer_devices(devices);
    }

    tracing::info!(
        devices = devices.len(),
        module_keys = module_keys.len(),
        loaded = loaded_count,
        hit_oom,
        elapsed_ms = began.elapsed().as_millis() as u64,
        "sanitizer pre-loaded open-key golden modules with single-module staggered pacing"
    );
}

/// Measures exact NVML process storage on `device` (if NVML reports this process) and settles it
/// into Storage Server's `DeviceStorage` (`Item::Sanitizer`).
pub(crate) fn settle_nvml_outside(
    client: Option<&StorageClient>,
    device: DeviceId,
    phase: &str,
    limit: u64,
) -> Result<Option<u64>> {
    let Some(measured) = measure_nvml(device, phase)? else {
        return Ok(None);
    };
    reserve_outside(client, device, measured, limit)?;
    Ok(Some(measured))
}

/// Headroom reserved on the first `PoisonPool` sizing attempt when `CUDA_MODULE_LOADING=LAZY` is
/// active so step 1's lazy cuBLASLt/NCCL cubin loads (`~16–48 MiB`) fit without triggering a
/// reclaim-and-retry pass. Never shrinks the selected row count below what fits in the full
/// post-warmup budget, and drops to zero after first-forward NVML is measured.
pub(super) const LAZY_CUBIN_FIRST_FORWARD_HEADROOM: u64 = 64 << 20;

/// Returns whether this process is running with `CUDA_MODULE_LOADING=LAZY`.
fn cuda_module_loading_is_lazy() -> bool {
    std::env::var("CUDA_MODULE_LOADING").is_ok_and(|value| value.eq_ignore_ascii_case("LAZY"))
}

/// Applies `lazy_headroom` to `agreed_avail` when selecting a batch without needlessly shrinking
/// the row count below what fits in `agreed_avail` alone.
pub(super) fn select_batch_with_lazy_headroom<F>(
    batches: &[ReplayBatch],
    layout: &CacheLayout,
    shape: &ReplayShape,
    limits: BatchLimits,
    lazy_headroom: u64,
    non_arena_for_plan: F,
) -> Option<(ReplayBatch, u64)>
where
    F: Fn(u32, &[Bucket]) -> u64,
{
    if lazy_headroom == 0 {
        let batch = select_fitting_batch(batches, layout, shape, limits, &non_arena_for_plan)?;
        return Some((batch, limits.avail_bytes));
    }

    let padded_avail = limits.avail_bytes.saturating_sub(lazy_headroom);
    let padded_limits = BatchLimits {
        avail_bytes: padded_avail,
        ..limits
    };
    let padded = select_fitting_batch(batches, layout, shape, padded_limits, &non_arena_for_plan);
    let unpadded = select_fitting_batch(batches, layout, shape, limits, &non_arena_for_plan)?;

    match padded {
        Some(batch) if batch.rows.len() >= unpadded.rows.len() => Some((batch, padded_avail)),
        _ => Some((unpadded, limits.avail_bytes)),
    }
}

/// Keeps per-device cuBLASLt handles initialized before `PoisonPool` sizing so
/// `settle_nvml_outside` observes the exact post-cuBLASLt NVML baseline (eliminating first-run
/// `PoisonPool` overshoot and reclaim-and-retry) and native GEMM kernels hit an already-loaded
/// cuBLASLt context on step 1.
struct CublasLtWarmup {
    lib: usize,
    destroy: Option<CublasLtDestroyFn>,
    handles: Vec<(DeviceId, usize)>,
}

impl CublasLtWarmup {
    /// Dynamically opens `libcublasLt` and initializes one handle per `device` sequentially with
    /// closed-loop pacing (overlapped with `load_ranks` on a background thread). Non-fatal if
    /// `libcublasLt` is absent (CPU-only tests) or if a device fails to initialize (the hard-limit
    /// reclaim-and-retry loop remains active as safety net).
    fn spawn(devices: Vec<DeviceId>) -> Option<std::thread::JoinHandle<Option<Self>>> {
        if devices.is_empty() {
            return None;
        }
        std::thread::Builder::new()
            .name("sanitizer-cublaslt-warmup".to_owned())
            .spawn(move || Self::init(&devices))
            .ok()
    }

    fn init(devices: &[DeviceId]) -> Option<Self> {
        let began = Instant::now();
        let mut lib: *mut std::ffi::c_void = std::ptr::null_mut();
        for soname in [
            c"libcublasLt.so.13",
            c"libcublasLt.so.12",
            c"libcublasLt.so",
        ] {
            // SAFETY: `soname` is a static NUL-terminated C string; `RTLD_LAZY | RTLD_LOCAL`
            // opens the vendor shared library without polluting global symbol resolution.
            lib = unsafe { libc::dlopen(soname.as_ptr(), libc::RTLD_LAZY | libc::RTLD_LOCAL) };
            if !lib.is_null() {
                break;
            }
        }
        if lib.is_null() {
            return None;
        }
        // SAFETY: `lib` is a valid `dlopen` handle and the symbol name is a static C string.
        let create_ptr = unsafe { libc::dlsym(lib, c"cublasLtCreate".as_ptr()) };
        // SAFETY: `lib` is a valid `dlopen` handle and the symbol name is a static C string.
        let destroy_ptr = unsafe { libc::dlsym(lib, c"cublasLtDestroy".as_ptr()) };
        if create_ptr.is_null() {
            // SAFETY: `lib` was returned by `dlopen` above and no handles were created.
            unsafe { libc::dlclose(lib) };
            return None;
        }
        // SAFETY: `cublasLtCreate` has C signature `int (*)(void**)`.
        let create =
            unsafe { std::mem::transmute::<*mut std::ffi::c_void, CublasLtCreateFn>(create_ptr) };
        let destroy = (!destroy_ptr.is_null()).then(|| {
            // SAFETY: `cublasLtDestroy` has C signature `int (*)(void*)`.
            unsafe { std::mem::transmute::<*mut std::ffi::c_void, CublasLtDestroyFn>(destroy_ptr) }
        });

        // Initialize cuBLASLt handles one device at a time through `sanitizer_module_pacer` with
        // closed-loop duty-cycle yielding so background warmup overlaps with host profiling without
        // colliding on the CUDA RM lock with staggered module loads or other colocated devices.
        let pace = effective_intra_step_pace(Duration::ZERO);
        let mut handles = Vec::with_capacity(devices.len());
        for (idx, &device) in devices.iter().enumerate() {
            let dev_began = Instant::now();
            let created = sanitizer_module_pacer().run(|| -> Option<(DeviceId, usize)> {
                let _guard = platform::DeviceGuard::new(device).ok()?;
                let mut handle: *mut std::ffi::c_void = std::ptr::null_mut();
                // SAFETY: `_guard` binds `device`'s primary CUDA context on this thread;
                // `cublasLtCreate` writes the created handle to `handle`.
                let status = unsafe { create(&mut handle) };
                if status == 0 && !handle.is_null() {
                    Some((device, handle as usize))
                } else {
                    tracing::info!(
                        device = device.0,
                        status,
                        "sanitizer cuBLASLt pre-init returned non-zero status; \
                         deferring to first forward"
                    );
                    None
                }
            });
            if let Some(pair) = created {
                handles.push(pair);
            }
            if idx + 1 < devices.len() {
                std::thread::sleep(pace.yield_for(dev_began.elapsed()));
            }
        }

        tracing::info!(
            devices = handles.len(),
            elapsed_ms = began.elapsed().as_millis() as u64,
            "sanitizer pre-initialized cuBLASLt handles with closed-loop pacing across devices"
        );
        Some(Self {
            lib: lib as usize,
            destroy,
            handles,
        })
    }

    /// Destroys all pre-initialized cuBLASLt handles in userspace before `PrimaryContext::reset_all`,
    /// pacing consecutive devices so orderly teardown does not stack driver locks across GPUs.
    fn shutdown(mut self, poisoned: bool) {
        self.destroy_all(poisoned);
    }

    fn destroy_all(&mut self, poisoned: bool) {
        if !poisoned && let Some(destroy) = self.destroy {
            let pace = effective_intra_step_pace(Duration::ZERO);
            let total = self.handles.len();
            for (idx, (device, raw)) in self.handles.drain(..).enumerate() {
                let began = Instant::now();
                if let Ok(_guard) = platform::DeviceGuard::new(device) {
                    // SAFETY: `raw` is a live `cublasLtHandle_t` created on `device` while its
                    // primary context is still active.
                    let _ = unsafe { destroy(raw as *mut std::ffi::c_void) };
                }
                if idx + 1 < total {
                    std::thread::sleep(pace.yield_for(began.elapsed()));
                }
            }
        } else {
            self.handles.clear();
        }
        if !poisoned && self.lib != 0 {
            // SAFETY: `self.lib` was opened by `dlopen` in `Self::init` and all handles from it
            // have been destroyed above.
            unsafe { libc::dlclose(self.lib as *mut std::ffi::c_void) };
            self.lib = 0;
        }
    }
}

impl Drop for CublasLtWarmup {
    fn drop(&mut self) {
        // Ensure any handle/dlopen refcount created before an early error return is released
        // even if `shutdown` was never called explicitly.
        self.destroy_all(false);
    }
}

/// RAII guard for the background cuBLASLt warmup thread so any early `Err` return in
/// `Session::load` joins the thread and drops its [`CublasLtWarmup`] cleanly instead of
/// leaking an orphan background thread concurrently invoking `cublasLtCreate`.
struct CublasLtWarmupGuard(Option<std::thread::JoinHandle<Option<CublasLtWarmup>>>);

impl CublasLtWarmupGuard {
    fn spawn(devices: Vec<DeviceId>) -> Self {
        Self(CublasLtWarmup::spawn(devices))
    }

    fn finish(mut self) -> Option<CublasLtWarmup> {
        self.join_inner()
    }

    fn join_inner(&mut self) -> Option<CublasLtWarmup> {
        match self.0.take() {
            Some(handle) => handle.join().unwrap_or_else(|_| {
                tracing::warn!(
                    "sanitizer cuBLASLt warmup thread panicked; continuing with lazy init"
                );
                None
            }),
            None => None,
        }
    }
}

impl Drop for CublasLtWarmupGuard {
    fn drop(&mut self) {
        // Joining drops any returned `CublasLtWarmup`, which orderly destroys handles and closes
        // `libcublasLt`.
        let _ = self.join_inner();
    }
}

/// Reusable page-locked host readback buffer for one sanitizer rank so every replay step issues a
/// single async DMA batch (`chosen`, `logits`, `future`, `lengths`) behind its forward without
/// pageable-memory staging stalls or per-step heap page faults.
struct PinnedReadback {
    device: DeviceId,
    buffer: Option<Arc<PinnedBuffer>>,
}

impl PinnedReadback {
    fn new(device: DeviceId) -> Self {
        Self {
            device,
            buffer: None,
        }
    }

    /// Returns a page-locked buffer holding at least `bytes`, growing geometrically on demand.
    fn ensure(&mut self, bytes: usize) -> crate::error::Result<Arc<PinnedBuffer>> {
        let needed = bytes.max(4096);
        if let Some(buffer) = &self.buffer
            && buffer.len() >= needed
        {
            return Ok(Arc::clone(buffer));
        }
        let alloc = needed.next_power_of_two();
        let buffer = Arc::new(PinnedBuffer::new(self.device, alloc)?);
        self.buffer = Some(Arc::clone(&buffer));
        Ok(buffer)
    }
}

/// One rank of pinned Gen 0 `GoldenRef` inside the sanitizer worker.
///
/// `GoldenRank` holds the epoch's initial trusted Gen 0 model, runner, kernels, keys, and
/// `PoisonPool` arena. Intermediate generation commits NEVER overwrite `GoldenRank`.
struct GoldenRank {
    model_runner: ModelRunner,
    device: DeviceId,
    stream: Stream,
    client: Option<Arc<StorageClient>>,
    store: Arc<WeightStore>,
    cache: Arc<Mutex<KvStorage>>,
    tables: PageTable,
    poison_layout: PoisonLayout,
    /// Exact-sized activation region for `GoldenRef`'s runner (zero headroom).
    region: Arc<Storage>,
    region_bytes: usize,
    /// Pinned Gen 0 model, runner, kernels, launch keys, and weight load order.
    model: Arc<PackageModel>,
    runner: step::ModelRunner,
    kernels: Arc<ops::Generation>,
    keys: Keys,
    golden_weights: Vec<(weights::WeightKey, bool)>,
    /// Whether the offline diagnostic difference kernels have been compiled for this rank.
    differences: bool,
    watch: Arc<Watch>,
    /// Reusable page-locked host staging for batched async replay step readback.
    readback: PinnedReadback,
    /// Cached `GoldenRef` full-batch outputs on the active `CalibratedPlan`; `None` on ranks that
    /// compute no logits (non-final pipeline stages or dedicated expert ranks).
    golden_outputs: Option<SuiteOutputs>,
    /// Bystander `PoisonPool` verification result from the winning `golden_full` pass, preserved
    /// so cross-epoch succession can reuse `golden_outputs` without dropping poison checks.
    golden_poison: Option<PoisonTampering>,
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

/// Opens, profiles, compiles, and loads a candidate of another model on one rank against pinned
/// Gen 0 `GoldenRef`, booking exact activation memory in Storage Server `DeviceStorage`
/// (`Item::Sanitizer`, zero headroom, zero pre-allocated diagnostic comparison region).
fn remodel_rank(
    compiler: &crate::modules::kernels::Compiler,
    buckets: &[Bucket],
    (rank, index): (&GoldenRank, usize),
    generation: u64,
    (sources, stated): (&Arc<ops::compute::Sources>, &GraphOptions),
    memory_limit: u64,
) -> std::result::Result<Candidate, Failure> {
    let began = Instant::now();
    let target = target(&rank.model_runner, stated);
    let aimed = rank
        .model_runner
        .aimed(&target)
        .map_err(|error| Failure::clean(format!("aiming the sanitizer rank: {error:#}")))?;
    let experts = aimed.experts();

    rank.watch.phase("opening candidate model");
    let opened = open_candidate(compiler, rank, (&aimed, &experts), generation, sources)?;
    let order = rank
        .store
        .finish()
        .map_err(|error| Failure::poisoned(format!("recording candidate weights: {error}")))?;
    let opened_at = began.elapsed();

    let unserved =
        Arc::new(crate::modules::kernels::generation(generation).with_sources(Arc::clone(sources)));
    let width = stated.num_draft_tokens.saturating_add(1);
    rank.watch.phase("profiling candidate model");
    let profile = rank
        .runner
        .profile_shadow_model(&opened.model, &unserved, buckets, width)
        .map_err(|error| Failure::clean(format!("profiling candidate model: {error}")))?;
    let mut keys = profile.keys.clone();
    keys.extend(opened.keys);
    let profiled_at = began.elapsed();

    let wanted = crate::modules::kernels::module_keys(&keys)
        .map_err(|error| Failure::clean(format!("reading candidate keys: {error:#}")))?;
    let missing: BTreeSet<builder::Key> = wanted
        .iter()
        .filter(|key| rank.kernels.module(key).is_none())
        .filter(|key| !opened.modules.iter().any(|(loaded, _)| loaded == *key))
        .cloned()
        .collect();
    rank.watch.phase("compiling and loading candidate modules");
    let mut loaded = compile_and_load(compiler, rank.device, &missing)?;
    loaded.extend(opened.modules);
    let compiled_at = began.elapsed();

    let unreached: Vec<builder::Key> = rank
        .kernels
        .module_keys()
        .filter(|key| !wanted.contains(*key))
        .cloned()
        .collect();
    let kernels = Arc::new(
        rank.kernels
            .next(generation)
            .with_sources(Arc::clone(sources))
            .without_modules(&unreached)
            .with_modules(loaded),
    );

    // Exact activation region allocation (zero headroom): reuse `GoldenRank`'s region when the
    // candidate's profiled peak fits; otherwise book exact VMM-rounded peak in `DeviceStorage`.
    let peak = (profile.peak as usize).max(1);
    let client = rank.client.as_deref();
    let mut prior_outside: Option<u64> = None;
    let (range, region) = match peak <= rank.region_bytes {
        true => (None, None),
        false => {
            let bytes = peak.next_multiple_of(SANITIZER_VMM_GRANULARITY);
            let base = match client {
                Some(client) => client
                    .sanitizer_usage(rank.device)
                    .map_err(|error| Failure::clean(format!("{error:#}")))?,
                None => 0,
            };
            let next = base
                .checked_add(bytes as u64)
                .ok_or_else(|| Failure::clean("sanitizer activation reservation overflow"))?;
            reserve_outside(client, rank.device, next, memory_limit)
                .map_err(|error| Failure::clean(format!("{error:#}")))?;
            prior_outside = Some(base);
            let region = Storage::linear(rank.device, bytes).map_err(|error| {
                let _ = reserve_outside(client, rank.device, base, memory_limit);
                Failure::poisoned(format!("allocating candidate activation region: {error}"))
            })?;
            (Some(region.lease()), Some((region, bytes)))
        }
    };
    rank.watch.phase("opening candidate runner");
    let runner = rank
        .runner
        .remodel_shadow(
            &opened.model,
            Arc::clone(&kernels),
            (range, profile.inputs.max(1)),
            &profile.profiles,
            width,
        )
        .map_err(|error| {
            if let Some(base) = prior_outside {
                let _ = reserve_outside(client, rank.device, base, memory_limit);
            }
            Failure::poisoned(format!("opening candidate runner: {error}"))
        })?;
    let _ = settle_nvml_outside(client, rank.device, "remodel_candidate", memory_limit)
        .map_err(|error| Failure::clean(format!("{error:#}")))?;

    tracing::info!(
        generation,
        rank = index,
        opens = opened.opens,
        profiled_buckets = buckets.len(),
        open_ms = opened_at.as_millis() as u64,
        profile_ms = (profiled_at - opened_at).as_millis() as u64,
        compile_ms = (compiled_at - profiled_at).as_millis() as u64,
        runner_ms = (began.elapsed() - compiled_at).as_millis() as u64,
        "sanitizer rank opened, profiled, and compiled candidate"
    );

    let changed = changed_paths(&rank.keys, &keys);
    Ok(Candidate {
        kernels,
        changed,
        replacement: Some((opened.model, *runner, region, order)),
        opens: opened.opens,
    })
}

struct Opened {
    model: Arc<PackageModel>,
    keys: Keys,
    modules: Vec<(builder::Key, Arc<ops::Image>)>,
    opens: u64,
}

fn open_candidate(
    compiler: &crate::modules::kernels::Compiler,
    rank: &GoldenRank,
    (aimed, experts): (&ModelRunner, &ops::family::ExpertOrder),
    generation: u64,
    sources: &Arc<ops::compute::Sources>,
) -> std::result::Result<Opened, Failure> {
    let keyed = Arc::new(
        rank.kernels
            .next(generation)
            .with_sources(Arc::clone(sources)),
    );
    let opened = load_model_weights(aimed, rank.store.as_ref(), experts, (rank.device, &keyed));
    let error = match opened {
        Ok((model, keys)) => {
            return Ok(Opened {
                model,
                keys,
                modules: Vec::new(),
                opens: 1,
            });
        }
        Err(error) if crate::modules::kernels::missing_module(&error) => error,
        Err(error) => {
            return Err(Failure::poisoned(format!(
                "opening candidate model: {error:#}"
            )));
        }
    };
    tracing::info!(
        generation,
        %error,
        "candidate open launches a kernel absent from GoldenRef: reading keys over meta weights"
    );
    rank.store.abandon();

    let opening = ops::Context::meta(None);
    opening.set_kernels(Arc::new(
        crate::modules::kernels::generation(generation).with_sources(Arc::clone(sources)),
    ));
    opening.record_launches();
    {
        let _guard = opening.enter();
        aimed.load_text(&weights::MetaWeights::new(), experts)
    }
    .map_err(|error| Failure::clean(format!("loading candidate meta model: {error:#}")))?;
    let open_keys: Keys = opening
        .take_launches()
        .into_iter()
        .map(|(operator, key, ..)| (operator, key))
        .collect();
    let missing: BTreeSet<builder::Key> = crate::modules::kernels::module_keys(&open_keys)
        .map_err(|error| Failure::clean(format!("reading candidate open keys: {error:#}")))?
        .into_iter()
        .filter(|key| keyed.module(key).is_none())
        .collect();
    let modules = compile_and_load(compiler, rank.device, &missing)?;
    let keyed = Arc::new(keyed.next(generation).with_modules(modules.clone()));
    let (model, keys) =
        load_model_weights(aimed, rank.store.as_ref(), experts, (rank.device, &keyed))
            .map_err(|error| Failure::poisoned(format!("opening candidate model: {error:#}")))?;
    Ok(Opened {
        model,
        keys: keys.into_iter().chain(open_keys).collect(),
        modules,
        opens: 3,
    })
}

type Replacement = (
    Arc<PackageModel>,
    step::ModelRunner,
    Option<(Arc<Storage>, usize)>,
    Vec<(weights::WeightKey, bool)>,
);

struct Candidate {
    kernels: Arc<ops::Generation>,
    changed: Vec<String>,
    replacement: Option<Replacement>,
    opens: u64,
}

struct StagedCandidate {
    generation: u64,
    candidates: Vec<Candidate>,
    outputs: Vec<Option<SuiteOutputs>>,
    worst: Option<(usize, f64)>,
}

struct Build {
    candidates: Vec<Candidate>,
}

type RankCompared = std::result::Result<(usize, f64, Option<String>), String>;

#[derive(Debug, Default, serde::Serialize, serde::Deserialize)]
struct Built {
    failure: Option<Stated>,
    changed: bool,
    opens: u64,
}

#[derive(Debug, serde::Serialize, serde::Deserialize)]
struct Decided {
    changed: bool,
    opens: u64,
}

impl Built {
    fn decide(parts: Vec<Self>) -> std::result::Result<Decided, Stated> {
        if let Some(failure) = first_failure(parts.iter().map(|part| part.failure.clone())) {
            return Err(failure);
        }
        Ok(Decided {
            changed: parts.iter().any(|part| part.changed),
            opens: parts.iter().map(|part| part.opens).sum(),
        })
    }
}

#[derive(Debug)]
pub(super) struct Failure {
    pub(super) reason: String,
    pub(super) poisoned: bool,
    pub(super) agreed: bool,
}

impl Failure {
    pub(super) fn clean(reason: impl Into<String>) -> Self {
        Self {
            reason: reason.into(),
            poisoned: false,
            agreed: false,
        }
    }

    pub(super) fn poisoned(reason: impl Into<String>) -> Self {
        Self {
            reason: reason.into(),
            poisoned: true,
            agreed: false,
        }
    }
}

type Stated = (String, bool);

fn first_failure(parts: impl IntoIterator<Item = Option<Stated>>) -> Option<Stated> {
    parts
        .into_iter()
        .flatten()
        .reduce(|first, next| match (first.1, next.1) {
            (false, true) => next,
            _ => first,
        })
}

/// Entry point of the independent non-MPS sanitizer child process.
///
/// Loads pinned Gen 0 `GoldenRef` over zero-copy read-only shared weights, runs the selected real
/// `ReplayBatch` (plus matched-sample `B/2 + B/2` self-calibration), serves `Verify` / `Commit` /
/// `Discard` / `Succeed` requests, and performs orderly userspace teardown on `Shutdown` (zero
/// `libc::_exit(0)` stalls).
pub(crate) fn run_sanitizer_worker(spec: RawFd, ipc: Option<RawFd>) -> Result<()> {
    // Bind an explicit isolated `SourceScope` for this sanitizer process so kernel source lookup
    // never relies on any process-wide fallback scope.
    let _source_scope = ops::SourceScope::new().enter();

    // Lower this sanitizer process's OS CPU scheduling priority so host-side Wasm compilation,
    // module loading, and replay pacing never preempt the live serving engine's threads.
    // SAFETY: `setpriority` on the calling process (`who = 0`) is safe and best-effort.
    unsafe {
        libc::setpriority(libc::PRIO_PROCESS, 0, SANITIZER_PROCESS_NICE);
    }

    // SAFETY: the parent engine created the sealed memfd exclusively for this process.
    let mut spec_file = unsafe { std::fs::File::from_raw_fd(spec) };
    let mut encoded = Vec::new();
    spec_file
        .read_to_end(&mut encoded)
        .context("reading the sanitizer specification")?;
    drop(spec_file);
    let spec: SanitizerSpec =
        service::msgpack::decode(&encoded).context("decoding the sanitizer specification")?;

    let began = Instant::now();
    let progress = Arc::new(Progress::default());
    let join = spec.launch.engine_config.worker.join_timeout;
    let peer_lost: Arc<Mutex<Option<String>>> = Arc::default();
    let (engine, peers) = match (&spec.role, ipc) {
        (
            Role::Member {
                instance,
                link,
                first_rank,
                ..
            },
            None,
        ) => {
            let lost_slot = Arc::clone(&peer_lost);
            let lost: Lost = Arc::new(move |reason: String| {
                tracing::error!(reason, "sanitizer member lost its leader link unexpectedly");
                let mut slot = service::lock(&lost_slot);
                if slot.is_none() {
                    *slot = Some(reason);
                }
            });
            let (member, requests) = Member::connect(
                link,
                (*instance, *first_rank, &spec.launch.host),
                Instant::now() + join,
                &progress,
                &lost,
            )?;
            let engine = SanitizerIpc {
                frames: None,
                requests: RequestFeed::Member {
                    requests,
                    lost: Arc::clone(&peer_lost),
                },
            };
            (engine, Peers::Member(member))
        }
        (Role::Member { .. }, Some(_)) => bail!("a sanitizer member speaks with its leader alone"),
        (_, None) => bail!("the sanitizer leader requires its engine IPC socket"),
        (role, Some(ipc)) => {
            // SAFETY: sets FD_CLOEXEC on this process's own IPC descriptor.
            unsafe { libc::fcntl(ipc, libc::F_SETFD, libc::FD_CLOEXEC) };
            // SAFETY: the parent engine created the socketpair exclusively for this process.
            let frames = Frames::new(unsafe { UnixStream::from_raw_fd(ipc) });
            let leader: Arc<OnceLock<Arc<Leader>>> = Arc::default();
            let (requests, request_tx) = listen(&frames, &progress, &leader)?;
            let peers = match role {
                Role::Leader {
                    instance,
                    members,
                    link,
                    ..
                } => {
                    let lost: Lost = {
                        let frames = frames.clone();
                        let lost_slot = Arc::clone(&peer_lost);
                        let request_tx = request_tx.clone();
                        Arc::new(move |reason: String| {
                            tracing::error!(
                                reason,
                                "sanitizer leader lost a cross-host member; signalling poisoned teardown"
                            );
                            let _ = frames.send(&SanitizerFrame::Failed {
                                reason: reason.clone(),
                                poisoned: true,
                            });
                            {
                                let mut slot = service::lock(&lost_slot);
                                if slot.is_none() {
                                    *slot = Some(reason.clone());
                                }
                            }
                            let _ = request_tx.send(Incoming::PeerLost(reason));
                        })
                    };
                    // SAFETY: listener fd inherited exclusively by this leader process.
                    let listener = unsafe { TcpListener::from_raw_fd(*link) };
                    let accepted = Leader::accept(
                        &listener,
                        (*members, *instance),
                        Instant::now() + join,
                        &lost,
                    );
                    let accepted = match accepted {
                        Ok(accepted) => Arc::new(accepted),
                        Err(error) => {
                            let _ = frames.send(&SanitizerFrame::Failed {
                                reason: format!("{error:#}"),
                                poisoned: true,
                            });
                            return Err(error);
                        }
                    };
                    let _ = leader.set(Arc::clone(&accepted));
                    Peers::Leader(accepted)
                }
                _ => Peers::Alone,
            };
            let engine = SanitizerIpc {
                frames: Some(frames),
                requests: RequestFeed::Leader(requests),
            };
            (engine, peers)
        }
    };

    let source_scope = ops::SourceScope::new();
    let _source_guard = source_scope.enter();

    let mut session = match Session::load(&spec, &progress, &peers) {
        Ok(session) => session,
        Err(error) => {
            engine.fail(&peers, &format!("{error:#}"));
            return Err(error);
        }
    };
    if let Some(reason) = service::lock(&peer_lost).take() {
        session.teardown(true);
        let _ = std::io::stderr().flush();
        return Err(anyhow!(
            "sanitizer lost a cross-host peer during startup: {reason}"
        ));
    }
    crate::process::state_shared_memory();
    let ranks = match peers.agree(session.ranks.len(), |parts| {
        parts.into_iter().sum::<usize>()
    }) {
        Ok(ranks) => ranks,
        Err(failure) => {
            session.teardown(true);
            let _ = std::io::stderr().flush();
            return Err(anyhow!(failure.reason));
        }
    };
    engine.send(&SanitizerFrame::Loaded {
        init_ms: began.elapsed().as_millis() as u64,
        ranks,
    })?;

    // `Session::load` already executed pinned Gen 0 `golden_full` with `PoisonPool` verification
    // and exact NVML enforcement; matched-sample `B/2 + B/2` self-calibration runs lazily only
    // when a candidate or cross-epoch comparison observes non-zero divergence or a layout change.
    if let Err(failure) = peers.agree((), drop) {
        session.teardown(true);
        let _ = std::io::stderr().flush();
        return Err(anyhow!(failure.reason));
    }
    engine.send(&SanitizerFrame::Ready {
        suite_ms: session.golden_full_elapsed.as_millis() as u64,
    })?;

    loop {
        let request = match engine.recv() {
            Incoming::Request(request) => request,
            Incoming::Closed => {
                // Engine closed its end cleanly: perform orderly userspace teardown before exit.
                if let Peers::Leader(leader) = &peers {
                    let _ = leader.relay(SanitizerRequest::Shutdown);
                }
                session.teardown(false);
                let _ = std::io::stderr().flush();
                return Ok(());
            }
            Incoming::PeerLost(reason) => {
                // Peer link broke outside an agreement: run poisoned userspace teardown so
                // outside-quota reservations and local CUDA resources are released cleanly
                // without an abrupt `std::process::exit(1)` driver teardown stall.
                tracing::error!(
                    reason,
                    "sanitizer lost a cross-host peer; running poisoned userspace teardown"
                );
                session.teardown(true);
                let _ = std::io::stderr().flush();
                return Err(anyhow!("sanitizer lost a cross-host peer: {reason}"));
            }
        };
        // Relay every collective request (including Shutdown!) to cross-host members in order.
        if let Peers::Leader(leader) = &peers
            && matches!(
                request,
                SanitizerRequest::Verify { .. }
                    | SanitizerRequest::Succeed { .. }
                    | SanitizerRequest::PublishReference
                    | SanitizerRequest::Shutdown
            )
            && let Err(error) = leader.relay(request.clone())
        {
            if matches!(request, SanitizerRequest::Shutdown) {
                session.teardown(false);
                let _ = std::io::stderr().flush();
                return Ok(());
            }
            engine.fail(
                &peers,
                &format!("relaying a request to the sanitizer's members: {error:#}"),
            );
            session.teardown(true);
            return Err(error);
        }

        let outcome = match request {
            SanitizerRequest::Diagnose => continue,
            SanitizerRequest::Verify {
                generation,
                stated,
                golden,
                tolerance,
                inter_step_pause_ms,
            } => session
                .verify(
                    generation,
                    (&stated, &golden),
                    tolerance,
                    Duration::from_millis(inter_step_pause_ms),
                    (&peers, &engine),
                )
                .map(|outcome| SanitizerFrame::Verified(Box::new(outcome))),
            SanitizerRequest::Succeed {
                predecessor,
                tolerance,
            } => session
                .succeed(predecessor, tolerance, &peers)
                .map(|succession| SanitizerFrame::Succeeded(Box::new(succession))),
            SanitizerRequest::PublishReference => session
                .publish(&peers)
                .and_then(|()| peers.agree((), drop))
                .map(|()| SanitizerFrame::Ack),
            SanitizerRequest::Shutdown => {
                // Orderly userspace teardown: destroys runners, caches, NCCL/NVLS communicators,
                // flushes deferred VMM unmaps, releases outside-quota ledger, and resets primary
                // contexts cleanly in userspace so live serving suffers zero `_exit(0)` stall.
                session.teardown(false);
                let _ = engine.send(&SanitizerFrame::Ack);
                let _ = std::io::stderr().flush();
                return Ok(());
            }
        };
        match outcome {
            Ok(frame) => {
                engine.send(&frame)?;
            }
            Err(failure) if failure.agreed && !peers.speaks() => {}
            Err(failure) => {
                let poisoned = failure.poisoned || (peers.spans_hosts() && !failure.agreed);
                match peers.speaks() {
                    true => {
                        let _ = engine.send(&SanitizerFrame::Failed {
                            reason: failure.reason,
                            poisoned,
                        });
                    }
                    false => engine.fail(&peers, &failure.reason),
                }
                if poisoned {
                    session.teardown(true);
                    let _ = std::io::stderr().flush();
                    return Err(anyhow!("sanitizer exited after a poisoned failure"));
                }
            }
        }
    }
}

enum Incoming {
    Request(SanitizerRequest),
    PeerLost(String),
    Closed,
}

enum RequestFeed {
    Leader(std::sync::mpsc::Receiver<Incoming>),
    Member {
        requests: std::sync::mpsc::Receiver<SanitizerRequest>,
        lost: Arc<Mutex<Option<String>>>,
    },
}

struct SanitizerIpc {
    frames: Option<Frames>,
    requests: RequestFeed,
}

impl SanitizerIpc {
    fn recv(&self) -> Incoming {
        match &self.requests {
            RequestFeed::Leader(requests) => requests.recv().unwrap_or(Incoming::Closed),
            RequestFeed::Member { requests, lost } => match requests.recv() {
                Ok(request) => Incoming::Request(request),
                Err(_) => match service::lock(lost).take() {
                    Some(reason) => Incoming::PeerLost(reason),
                    None => Incoming::Closed,
                },
            },
        }
    }

    fn send(&self, frame: &SanitizerFrame) -> Result<()> {
        match &self.frames {
            Some(frames) => frames.send(frame),
            None => Ok(()),
        }
    }

    fn fail(&self, peers: &Peers, reason: &str) {
        match peers {
            Peers::Member(member) => member.failed(reason),
            Peers::Alone | Peers::Leader(_) => {
                let _ = self.send(&SanitizerFrame::Failed {
                    reason: reason.to_owned(),
                    poisoned: true,
                });
            }
        }
    }
}

fn listen(
    frames: &Frames,
    progress: &Arc<Progress>,
    leader: &Arc<OnceLock<Arc<Leader>>>,
) -> Result<(
    std::sync::mpsc::Receiver<Incoming>,
    std::sync::mpsc::Sender<Incoming>,
)> {
    let mut reader = frames.reader()?;
    let (frames, progress, leader) = (frames.clone(), Arc::clone(progress), Arc::clone(leader));
    let (sender, requests) = std::sync::mpsc::channel();
    let reader_tx = sender.clone();
    std::thread::Builder::new()
        .name("sanitizer-requests".to_owned())
        .spawn(move || {
            loop {
                match read_frame::<SanitizerRequest>(&mut reader) {
                    Ok(SanitizerRequest::Diagnose) => {
                        let mut standings = progress.report();
                        let silent = match leader.get() {
                            Some(leader) => {
                                let (members, silent) = leader.diagnose();
                                standings.extend(members);
                                silent
                            }
                            None => Vec::new(),
                        };
                        let report = SanitizerFrame::Diagnosis { standings, silent };
                        if frames.send(&report).is_err() {
                            break;
                        }
                    }
                    Ok(request) => {
                        let shutting_down = matches!(request, SanitizerRequest::Shutdown);
                        if reader_tx.send(Incoming::Request(request)).is_err() || shutting_down {
                            break;
                        }
                    }
                    Err(_) => break,
                }
            }
        })
        .context("starting the sanitizer's request reader")?;
    Ok((requests, sender))
}

#[derive(Clone)]
struct Frames(Arc<Mutex<UnixStream>>);

impl Frames {
    fn new(ipc: UnixStream) -> Self {
        Self(Arc::new(Mutex::new(ipc)))
    }

    fn send(&self, frame: &SanitizerFrame) -> Result<()> {
        write_frame(&mut *service::lock(&self.0), frame)
    }

    fn reader(&self) -> Result<UnixStream> {
        service::lock(&self.0)
            .try_clone()
            .context("sharing the sanitizer's socket with its reader")
    }
}

fn spawn_rank<'scope, T: Send + 'scope>(
    scope: &'scope Scope<'scope, '_>,
    index: usize,
    work: impl FnOnce() -> T + Send + 'scope,
) -> std::io::Result<ScopedJoinHandle<'scope, T>> {
    std::thread::Builder::new()
        .name(format!("sanitizer-rank-{index}"))
        .spawn_scoped(scope, work)
}

fn meeting(spec: &SanitizerSpec) -> Result<Meeting> {
    let world = || {
        spec.launch
            .world
            .as_ref()
            .context("a multi-host sanitizer serves an engine of no world")
    };
    let rendezvous = |listener, endpoint: &str, instance| -> Result<Meeting> {
        Ok(Meeting::World(Rendezvous {
            listener,
            endpoint: endpoint.to_owned(),
            epoch: world()?.scheduler,
            formation: instance,
            timeout: spec.launch.engine_config.worker.join_timeout,
        }))
    };
    match &spec.role {
        Role::Alone => Ok(Meeting::Local),
        Role::Leader {
            instance,
            ranks,
            rendezvous: endpoint,
            ..
        } => {
            // SAFETY: listener fd inherited exclusively by this leader process.
            let listener = unsafe { TcpListener::from_raw_fd(*ranks) };
            rendezvous(Some(listener), endpoint, *instance)
        }
        Role::Member {
            instance,
            rendezvous: endpoint,
            ..
        } => rendezvous(None, endpoint, *instance),
    }
}

/// Sanitizer worker session holding pinned Gen 0 `GoldenRef`, the active real [`CalibratedPlan`],
/// the matched-sample `B/2 + B/2` [`CalibrationBaseline`], and the configured `memory_limit`
/// enforced authoritatively by Storage Server `DeviceStorage` (`OutsideBound` + `DeviceBound`).
pub(super) struct Session {
    compiler: Arc<crate::modules::kernels::Compiler>,
    memory_limit: u64,
    ranks: Vec<GoldenRank>,
    plan: CalibratedPlan,
    shape: ReplayShape,
    page: u32,
    calibration: CalibrationBaseline,
    calibrated: bool,
    staged: Option<StagedCandidate>,
    identity: Identity,
    publisher: Publisher,
    inter_step_pause: Duration,
    golden_full_elapsed: Duration,
    cublaslt: Option<CublasLtWarmup>,
}

impl Session {
    /// Loads pinned Gen 0 `GoldenRef` over zero-copy RO shared weights and builds the real
    /// [`CalibratedPlan`] + `PoisonPool` arena within `spec.memory_limit`.
    fn load(spec: &SanitizerSpec, progress: &Progress, peers: &Peers) -> Result<Self> {
        if spec.batches.is_empty() {
            bail!(
                "sanitizer started with zero real ReplayBuffer batches (synthetic fallback is \
                 prohibited)"
            );
        }

        let golden = judged(&spec.golden);
        let mut launch = spec.launch.clone();
        let config = &mut launch.engine_config;
        config.cuda_graph.clone_from(&golden.cuda_graph);
        config.max_logprobs = golden.max_logprobs;
        config.speculative.num_draft_tokens = golden.num_draft_tokens;
        config.speculative.rejection_sample_method = golden.rejection_sample_method;
        config.speculative.draft_sample_method = golden.draft_sample_method;
        config.speculative.synthetic_acceptance_length = golden.synthetic_acceptance_length;
        config.speculative.model = None;
        config.speculative.model_dir = golden.drafter.as_ref().map(PathBuf::from);
        config.package.clone_from(&golden.package);
        config.builtins.clone_from(&golden.builtins);
        let launch = &launch;

        crate::modules::kernels::serve(launch)?;

        // Overlap staggered CUDA primary context retention (one GPU at a time with closed-loop
        // pacing so all colocated GPUs never lock the NVIDIA RM driver simultaneously), builder
        // environment/toolchain resolution, and Wasm runner module loading across host threads.
        let preload_ordinals: Vec<DeviceId> = launch
            .devices
            .iter()
            .filter_map(|&ordinal| i32::try_from(ordinal).ok().map(DeviceId))
            .collect();
        let ctx_preload = if preload_ordinals.is_empty() {
            None
        } else {
            let pace = effective_intra_step_pace(Duration::ZERO);
            Some(
                std::thread::Builder::new()
                    .name("sanitizer-ctx-preload".to_owned())
                    .spawn(move || {
                        staggered_device_init(&preload_ordinals, pace, |device| {
                            platform::PrimaryContext::retain(device)
                        })
                    })
                    .context("spawning sanitizer CUDA primary context preload thread")?,
            )
        };
        let pre_resolved_env = spec.pre_resolved_env.clone();
        let environment = if pre_resolved_env.is_some() {
            None
        } else {
            Some(
                crate::modules::kernels::Syncing::spawn()
                    .context("spawning the sanitizer builder environment's sync")?,
            )
        };

        let model_runner = ModelRunner::of(launch, None)?;

        let preloaded_results = match ctx_preload {
            Some(handle) => handle
                .join()
                .map_err(|_| anyhow!("sanitizer CUDA primary context preload panicked"))?,
            None => Vec::new(),
        };
        let mut _preloaded_contexts = Vec::with_capacity(preloaded_results.len());
        let mut preloaded_devices = Vec::with_capacity(preloaded_results.len());
        for (device, outcome) in preloaded_results {
            match outcome {
                Ok(ctx) => {
                    _preloaded_contexts.push(ctx);
                    preloaded_devices.push(device);
                }
                Err(err) if err.is_out_of_memory() => {
                    tracing::info!(
                        %err,
                        "sanitizer CUDA primary context preload hit OOM before registration; \
                         deferring to rank load"
                    );
                }
                Err(err) => {
                    return Err(err).context("preloading sanitizer CUDA primary context");
                }
            }
        }
        // Pre-initialize cuBLASLt sequentially with closed-loop pacing across preloaded GPUs
        // overlapped with module pre-load and `load_ranks` so driver/cuBLASLt memory is resident
        // and measured accurately before `PoisonPool` sizing. The RAII guard joins and destroys
        // handles cleanly if any step before `finish()` returns an error.
        let cublaslt_warmup = CublasLtWarmupGuard::spawn(preloaded_devices.clone());
        let compiler = crate::modules::kernels::start(launch, false, || match pre_resolved_env {
            Some((env, mut toolchain)) => {
                toolchain.rebuild_identities();
                Ok((env, toolchain))
            }
            None => match environment {
                Some(syncing) => syncing.wait(),
                None => crate::modules::kernels::environment(),
            },
        })?
        .context("the sanitizer computes on devices and compiles their modules")?;
        let function = |decode: bool| -> Cow<'static, str> {
            model_runner
                .buckets()
                .iter()
                .find(|bucket| bucket.is_decode() == decode && !bucket.is_expert_join())
                .map_or(
                    Cow::Borrowed(if decode { "decode" } else { "prefill" }),
                    |bucket| bucket.function.clone(),
                )
        };
        let shape_draft = ReplayShape {
            max_model_len: launch.engine_config.model.max_model_len,
            prefill: function(false),
            decode: function(true),
            decode_rows: model_runner
                .buckets()
                .iter()
                .filter(|bucket| bucket.is_decode() && !bucket.is_expert_join())
                .map(|bucket| bucket.rows)
                .max()
                .unwrap_or(1),
            drafts: launch.engine_config.speculative.num_draft_tokens,
            max_prefill_chunk: launch
                .engine_config
                .scheduler
                .chunked_prefill_size
                .map_or(512, |size| size.get() as u32),
            vocabulary: 0,
        };
        let page = model_runner.page_tokens();

        // Pre-profile the exact union of buckets for every candidate real batch (and its halved
        // shrink sizes) so any batch chosen by `select_fitting_batch` under `agreed_avail` is
        // guaranteed to have profiled graphs on every rank.
        let (mut buckets, slots) = candidate_buckets(&spec.batches, &shape_draft, page)?;
        buckets.extend(
            model_runner
                .buckets()
                .iter()
                .filter(|bucket| bucket.is_expert_join())
                .cloned(),
        );
        let served = Buckets::new(buckets);

        let model_runners: Vec<ModelRunner> = model_runner
            .ranks()?
            .into_iter()
            .map(|rank| rank.with_slots(slots + 1).with_buckets(served.clone()))
            .collect();
        if model_runners.is_empty() {
            bail!("the sanitizer's launch places no rank on this host");
        }

        let open_keys = discover_open_keys(&model_runners);
        let mut loaded = if open_keys.as_ref().is_some_and(BTreeSet::is_empty) {
            // Universal fast path: `load_model_weights` launches no kernels, so let `load_ranks`
            // form the real NCCL/symmetric communicators and profile the exact sanitizer keys
            // without loading any CUDA module, then stagger-load 100% of those exact keys one
            // `(module, device)` pair at a time under `sanitizer_module_pacer`.
            let mut loaded = load_ranks(
                model_runners,
                Backing::Sanitizer {
                    storage: &spec.storage,
                    compiler: None,
                    engine_id: super::SANITIZER_ENGINE_ID,
                },
                launch,
                meeting(spec)?,
            )?;
            load_golden_modules_staggered(&compiler, &mut loaded)?;
            loaded
        } else {
            preload_open_key_modules_staggered(
                &compiler,
                &model_runners,
                launch,
                &preloaded_devices,
                open_keys,
            );
            let loaded = load_ranks(
                model_runners,
                Backing::Sanitizer {
                    storage: &spec.storage,
                    compiler: Some(&compiler),
                    engine_id: super::SANITIZER_ENGINE_ID,
                },
                launch,
                meeting(spec)?,
            )?;
            // Drop any pre-loaded image not retained by `Backing::Sanitizer`'s `rank.kernels`
            // before measuring exact post-warmup NVML baseline and sizing `PoisonPool`.
            let _ = compiler.release_unused_images();
            loaded
        };

        let cublaslt = cublaslt_warmup.finish();
        let loaded_devices: Vec<DeviceId> = loaded
            .iter()
            .filter_map(|rank| rank.model_runner.device())
            .collect();
        settle_sanitizer_devices(&loaded_devices);

        let memory_limit = spec.memory_limit;
        let mut baselines: Vec<u64> = Vec::with_capacity(loaded.len());
        for rank in &loaded {
            let device = rank
                .model_runner
                .device()
                .context("a sanitizer rank serves no device")?;
            let measured = settle_nvml_outside(
                rank.client.as_deref(),
                device,
                "load_golden_ref",
                memory_limit,
            )?;
            let baseline = measured.unwrap_or(0);
            baselines.push(baseline);
            tracing::info!(
                device = device.0,
                post_warmup_nvml = ?measured,
                available = memory_limit.saturating_sub(baseline),
                limit = memory_limit,
                "sanitizer measured exact post-warmup GPU baseline before PoisonPool sizing"
            );
        }

        // Now that `layout` and `vocabulary` are known and base process bytes are measured,
        // select a real `ReplayBatch` whose exact `PoisonPool` + fixed KV structures + per-bucket
        // activation region fit strictly within `memory_limit`. Run `golden_full` to observe any
        // first-forward CUDA/cuBLASLt lazy runtime initialization via NVML; if it exceeds
        // `memory_limit`, reclaim the oversized `PoisonPool`/runner, re-measure the exact
        // post-init NVML baseline, and retry with strictly fewer rows (zero estimation).
        let vocabulary = loaded[0].text()?.model.vocabulary();
        let layout = Arc::clone(service::lock(&loaded[0].text()?.cache).layout());
        let shape = ReplayShape {
            vocabulary,
            ..shape_draft
        };
        let meta_caches: Vec<Arc<Mutex<crate::storage::pool::KvStorage>>> = loaded
            .iter()
            .map(|rank| Ok(Arc::clone(&rank.text()?.cache)))
            .collect::<Result<Vec<_>>>()?;
        let base_model_runners: Vec<ModelRunner> = loaded
            .iter()
            .map(|rank| rank.model_runner.clone())
            .collect();
        let first_rank = loaded
            .iter()
            .map(|rank| rank.model_runner.rank())
            .min()
            .unwrap_or_default();
        let publisher = Publisher::new(spec.storage.clone(), first_rank);
        let inter_step_pause = Duration::from_millis(spec.inter_step_pause_ms);

        // When comparing against a predecessor epoch's published `GoldenRef`, prefer narrowing
        // verbatim row counts (`0..k`, matching `is_verbatim_row_prefix`) over prefix trimming,
        // which alters prompt tokens and forces `Uncompared("rebuilding GoldenRef")`.
        let prefer_verbatim = crate::process::topology::ranks::beside(&spec.launch).is_some();
        let mut measured_open_overheads: Vec<u64> = vec![0; loaded.len()];
        let mut max_rows_cap: Option<usize> = None;
        let mut max_tokens_cap: Option<usize> = None;
        let mut prev_attempt: Option<(usize, usize, u64)> = None;
        let (ranks, plan, golden_full_elapsed) = loop {
            let min_avail_bytes = baselines
                .iter()
                .zip(&measured_open_overheads)
                .map(|(&baseline, &overhead)| {
                    memory_limit.saturating_sub(baseline.saturating_add(overhead))
                })
                .min()
                .unwrap_or(0);
            let agreed_avail = peers
                .agree(min_avail_bytes, |parts| {
                    parts.into_iter().min().unwrap_or(0)
                })
                .map_err(|failure| anyhow!(failure.reason))?;
            let non_arena_for_plan = |selected_slots: u32, selected_buckets: &[Bucket]| -> u64 {
                sanitizer_non_arena_bytes(&loaded, selected_slots, selected_buckets)
            };
            let effective_replay_tokens =
                max_tokens_cap.map_or(spec.replay_tokens, |cap| spec.replay_tokens.min(cap));
            let lazy_headroom = if prev_attempt.is_none() && cuda_module_loading_is_lazy() {
                LAZY_CUBIN_FIRST_FORWARD_HEADROOM
            } else {
                0
            };
            let (selected_batch, sizing_avail) = select_batch_with_lazy_headroom(
                &spec.batches,
                &layout,
                &shape,
                BatchLimits {
                    max_replay_tokens: effective_replay_tokens,
                    max_rows_cap,
                    avail_bytes: agreed_avail,
                    prefer_verbatim,
                },
                lazy_headroom,
                non_arena_for_plan,
            )
            .ok_or_else(|| {
                anyhow!(
                    "no real ReplayBuffer batch fits within sanitizer_config.memory_limit \
                     ({} bytes; available budget {agreed_avail} bytes, max_rows_cap={max_rows_cap:?}, \
                     max_tokens_cap={max_tokens_cap:?}) and replay_tokens ({})",
                    spec.memory_limit,
                    spec.replay_tokens
                )
            })?;
            let plan = CalibratedPlan::build(&selected_batch, &shape, page)?;
            let selected_slots = plan.full.slots + 1;
            let selected_non_arena = non_arena_for_plan(selected_slots, &plan.all_buckets);
            let unit = crate::storage::pool::layout::MAX_ALIGN;
            let arena_budget =
                (sizing_avail.saturating_sub(selected_non_arena) / unit).saturating_mul(unit);
            let poison_layout = build_poison_layout(&layout, &plan.full.pages, Some(arena_budget));
            let memories = open_sanitizer_ranks(
                &mut loaded,
                selected_slots,
                poison_layout.total_bytes,
                &plan.all_buckets,
                &baselines,
                memory_limit,
            )?;

            tracing::info!(
                batch_seq = plan.batch.seq,
                rows = plan.batch.rows.len(),
                total_tokens = plan.batch.total_tokens(),
                full_steps = plan.full.steps.len(),
                scored_steps = plan.full.scored_step_count(),
                halves = plan.halves.len(),
                poison_total_bytes = poison_layout.total_bytes,
                bystander_guards = poison_layout.bystander_ranges.len(),
                "sanitizer configured CalibratedPlan and PoisonPool from real ReplayBuffer batch"
            );

            let watches: Vec<Arc<Watch>> = loaded
                .iter()
                .map(|rank| progress.watch(rank.model_runner.rank() as usize))
                .collect();
            let pages = &plan.full.pages;
            let mut ranks: Vec<GoldenRank> =
                std::thread::scope(|scope| -> Result<Vec<GoldenRank>> {
                    let handles: Vec<_> = loaded
                        .iter_mut()
                        .zip(memories)
                        .zip(watches)
                        .enumerate()
                        .map(|(index, ((rank, memory), watch))| {
                            spawn_rank(scope, index, move || -> Result<GoldenRank> {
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
                                let runner = text
                                    .runner
                                    .take()
                                    .context("a sanitizer rank was not opened")?;
                                let rank_layout = Arc::clone(service::lock(&text.cache).layout());
                                let rank_poison =
                                    build_poison_layout(&rank_layout, pages, Some(arena_budget));
                                let tables = poison_tables(&rank_layout, pages, &rank_poison)?;
                                service::lock(&text.cache)
                                    .sync_tables(&tables, Some(&memory.stream))?;
                                memory.stream.synchronize()?;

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
                                    runner,
                                    kernels: Arc::clone(&rank.kernels),
                                    keys: rank.keys.clone(),
                                    golden_weights: rank.weights.clone(),
                                    differences: false,
                                    watch,
                                    readback: PinnedReadback::new(device),
                                    golden_outputs: None,
                                    golden_poison: None,
                                })
                            })
                            .with_context(|| format!("starting sanitizer rank {index}'s thread"))
                        })
                        .collect::<Result<Vec<_>>>()?;
                    handles
                        .into_iter()
                        .map(|handle| {
                            handle.join().map_err(|_| {
                                anyhow!(
                                    "initializing a sanitizer rank's PoisonPool tables panicked"
                                )
                            })?
                        })
                        .collect()
                })?;

            // Execute `golden_full` to warm all first-launch CUDA/cuBLASLt runtime handles,
            // check bystander `PoisonPool` integrity on the Gen 0 baseline, and verify exact
            // post-forward NVML storage stays strictly within `memory_limit`.
            let full_began = Instant::now();
            let full_outputs = run_replay_suites(
                &mut ranks,
                None,
                &plan.full,
                None,
                "golden_full",
                inter_step_pause,
                true,
            )?;
            let full_elapsed = full_began.elapsed();

            let mut local_measured: Vec<(DeviceId, Option<u64>)> = Vec::with_capacity(ranks.len());
            let mut local_over: Option<u64> = None;
            for (rank, loaded_rank) in ranks.iter().zip(&loaded) {
                let measured = measure_nvml(rank.device, "after_golden_full")?;
                // Reserve room for the exact profiled offline per-operator diagnostic scratch
                // (`shadow_peak`) so post-rejection `compare_rank_offline` stays strictly within
                // `memory_limit` without estimation or limit relaxation.
                let rank_diag = sanitizer_diagnostic_bytes(loaded_rank, &plan.full.buckets);
                if let Some(bytes) = measured {
                    let peak_with_diag = bytes.saturating_add(rank_diag);
                    if peak_with_diag > memory_limit {
                        local_over = Some(
                            local_over.map_or(peak_with_diag, |prev| prev.max(peak_with_diag)),
                        );
                    }
                }
                local_measured.push((rank.device, measured));
            }
            let any_over = peers
                .agree(local_over, |parts| parts.into_iter().flatten().max())
                .map_err(|failure| anyhow!(failure.reason))?;

            if let Some(peak_nvml) = any_over {
                let prev_rows = plan.batch.rows.len();
                let prev_tokens = plan.batch.total_tokens();
                let prev_arena = poison_layout.total_bytes;
                let already_retried_shape = prev_attempt
                    .is_some_and(|(rows, tokens, _)| rows == prev_rows && tokens == prev_tokens);
                if prev_rows > 1 || prev_tokens > 1 || !already_retried_shape {
                    tracing::info!(
                        prev_rows,
                        prev_tokens,
                        prev_arena,
                        peak_nvml,
                        limit = memory_limit,
                        "first-forward NVML plus exact offline diagnostic scratch exceeded sanitizer_config.memory_limit; reclaiming PoisonPool/runner and retrying with exact measured baseline"
                    );
                    // Reclaim every byte of the oversized `PoisonPool`, `StepPages`, `Slots`, and
                    // activation region while keeping CUDA context, NCCL communicators, modules, RO
                    // weights, and newly warmed cuBLASLt handles intact.
                    let pending = std::sync::Mutex::new(
                        ranks
                            .into_iter()
                            .zip(loaded.iter_mut())
                            .zip(meta_caches.iter().zip(base_model_runners.iter()))
                            .enumerate()
                            .collect::<std::collections::VecDeque<_>>(),
                    );
                    let reclaim_one = |(mut rank, loaded_rank): (GoldenRank, &mut LoadedRank),
                                       (meta_cache, base_mr): (
                        &Arc<Mutex<KvStorage>>,
                        &ModelRunner,
                    )| {
                        let _ = rank.stream.synchronize();
                        let member = rank.runner.leave_union();
                        drop(rank.runner);
                        drop(rank.cache);
                        drop(rank.region);
                        drop(rank.readback);
                        let Loaded::Text(text) = &mut loaded_rank.loaded;
                        text.cache = Arc::clone(meta_cache);
                        loaded_rank.model_runner = base_mr.clone();
                        if let Some(member) = member {
                            let _ = member.release();
                        }
                        drop(rank.stream);
                    };
                    std::thread::scope(|scope| {
                        let count = service::lock(&pending).len();
                        let mut handles = Vec::with_capacity(count);
                        for index in 0..count {
                            let pending = &pending;
                            let reclaim_one = &reclaim_one;
                            match spawn_rank(scope, index, move || {
                                if let Some((_, (pair, bases))) = service::lock(pending).pop_front()
                                {
                                    reclaim_one(pair, bases);
                                }
                            }) {
                                Ok(handle) => handles.push(handle),
                                Err(error) => {
                                    tracing::warn!(
                                        rank = index,
                                        %error,
                                        "spawning sanitizer reclaim thread failed; reclaiming inline"
                                    );
                                }
                            }
                        }
                        while let Some((_, (pair, bases))) = service::lock(&pending).pop_front() {
                            reclaim_one(pair, bases);
                        }
                        for handle in handles {
                            let _ = handle.join();
                        }
                    });
                    platform::reclaim::flush()
                        .context("flushing reclaimed sanitizer PoisonPool/runner allocations")?;
                    for (idx, ((rank, baseline_slot), overhead_slot)) in loaded
                        .iter()
                        .zip(baselines.iter_mut())
                        .zip(measured_open_overheads.iter_mut())
                        .enumerate()
                    {
                        let device = rank
                            .model_runner
                            .device()
                            .context("a sanitizer rank serves no device")?;
                        settle_sanitizer_device(device);
                        let post_reclaim = settle_nvml_outside(
                            rank.client.as_deref(),
                            device,
                            "after_reclaim_driver_warmup",
                            memory_limit,
                        )?;
                        *baseline_slot = post_reclaim.unwrap_or(0);
                        let prev_fixed = sanitizer_fixed_bytes(rank, selected_slots).unwrap_or(0);
                        let prev_region =
                            sanitizer_region_bytes(rank, selected_slots, &plan.all_buckets)
                                .unwrap_or(0);
                        if let Some(prev_measured) = local_measured[idx].1 {
                            let delta = observed_open_overhead(
                                prev_measured,
                                prev_arena,
                                *baseline_slot,
                                prev_fixed.saturating_add(prev_region),
                            );
                            *overhead_slot = (*overhead_slot).max(delta);
                        }
                        tracing::info!(
                            device = device.0,
                            post_reclaim_nvml = ?post_reclaim,
                            observed_open_overhead = *overhead_slot,
                            available = memory_limit
                                .saturating_sub(baseline_slot.saturating_add(*overhead_slot)),
                            limit = memory_limit,
                            "sanitizer reclaimed oversized PoisonPool/runner and measured exact post-driver-init baseline"
                        );
                    }
                    // Strictly descend `(rows, total_tokens, arena_bytes)`:
                    // 1. First keep `(prev_rows, prev_tokens)` if a strictly smaller compact
                    //    `PoisonPool` now fits (preserving `batch_digest`);
                    // 2. Else keep `prev_rows` with a strictly shorter real prefix window if one
                    //    fits under `next_agreed_avail` (preserving `B/2` batch width, e.g. `4`);
                    // 3. Else drop row count to `prev_rows - 1` with untrimmed prefix budget.
                    let next_min_avail = baselines
                        .iter()
                        .zip(&measured_open_overheads)
                        .map(|(&baseline, &overhead)| {
                            memory_limit.saturating_sub(baseline.saturating_add(overhead))
                        })
                        .min()
                        .unwrap_or(0);
                    let next_agreed_avail = peers
                        .agree(next_min_avail, |parts| parts.into_iter().min().unwrap_or(0))
                        .map_err(|failure| anyhow!(failure.reason))?;
                    let local_compact_fits = !already_retried_shape
                        && next_agreed_avail
                            .checked_sub(selected_non_arena)
                            .is_some_and(|budget| {
                                let unit = crate::storage::pool::layout::MAX_ALIGN;
                                let aligned_budget = (budget / unit).saturating_mul(unit);
                                let compact = build_poison_layout(
                                    &layout,
                                    &plan.full.pages,
                                    Some(aligned_budget),
                                );
                                let aligned =
                                    compact.total_bytes.div_ceil(unit).saturating_mul(unit);
                                compact.total_bytes < prev_arena && aligned <= aligned_budget
                            });
                    let local_shorter_prefix_fits = prev_tokens > 1
                        && select_fitting_batch(
                            &spec.batches,
                            &layout,
                            &shape,
                            BatchLimits {
                                max_replay_tokens: spec.replay_tokens.min(prev_tokens - 1),
                                max_rows_cap: Some(prev_rows),
                                avail_bytes: next_agreed_avail,
                                prefer_verbatim: false,
                            },
                            |selected_slots, selected_buckets| {
                                sanitizer_non_arena_bytes(&loaded, selected_slots, selected_buckets)
                            },
                        )
                        .is_some_and(|cand| {
                            cand.rows.len() == prev_rows && cand.total_tokens() < prev_tokens
                        });
                    let (compact_fits, shorter_prefix_fits) = peers
                        .agree((local_compact_fits, local_shorter_prefix_fits), |parts| {
                            let mut compact_all = true;
                            let mut shorter_all = true;
                            for (c, s) in parts {
                                compact_all &= c;
                                shorter_all &= s;
                            }
                            (compact_all, shorter_all)
                        })
                        .map_err(|failure| anyhow!(failure.reason))?;
                    if compact_fits {
                        prev_attempt = Some((prev_rows, prev_tokens, prev_arena));
                        max_rows_cap = Some(prev_rows);
                        max_tokens_cap = Some(prev_tokens);
                        continue;
                    }
                    let next_cap = prev_rows.saturating_sub(1);
                    if prefer_verbatim && next_cap >= 1 {
                        prev_attempt = Some((prev_rows, prev_tokens, prev_arena));
                        max_rows_cap = Some(next_cap);
                        max_tokens_cap = None;
                        continue;
                    }
                    if shorter_prefix_fits {
                        prev_attempt = Some((prev_rows, prev_tokens, prev_arena));
                        max_rows_cap = Some(prev_rows);
                        max_tokens_cap = Some(prev_tokens - 1);
                        continue;
                    }
                    if next_cap >= 1 {
                        prev_attempt = Some((prev_rows, prev_tokens, prev_arena));
                        max_rows_cap = Some(next_cap);
                        max_tokens_cap = None;
                        continue;
                    }
                    // No smaller layout or row count remains: report exact measured failure cleanly.
                    for (rank, &(_, measured)) in loaded.iter().zip(&local_measured) {
                        if let Some(bytes) = measured {
                            let device = rank
                                .model_runner
                                .device()
                                .context("a sanitizer rank serves no device")?;
                            reserve_outside(rank.client.as_deref(), device, bytes, memory_limit)?;
                        }
                    }
                    bail!(
                        "sanitizer exceeded sanitizer_config.memory_limit ({memory_limit} bytes; \
                         peak {peak_nvml}) even at minimum row count and compact PoisonPool guards"
                    );
                }
            }

            // Settle driver-attributed bytes into `Item::Sanitizer` in parallel across devices
            // and record exact post-forward NVML into `DeviceStorage` (enforcing `OutsideBound`).
            let devices: Vec<DeviceId> = local_measured.iter().map(|&(device, _)| device).collect();
            settle_sanitizer_devices(&devices);
            for (rank, (_, measured)) in ranks.iter().zip(local_measured) {
                if let Some(bytes) = measured {
                    reserve_outside(rank.client.as_deref(), rank.device, bytes, memory_limit)?;
                }
            }
            for (rank, (outputs, poison)) in ranks.iter_mut().zip(full_outputs) {
                rank.golden_outputs = outputs;
                rank.golden_poison = poison;
            }
            break (ranks, plan, full_elapsed);
        };

        let identity = Identity {
            checkpoint: loaded[0].model_runner.checkpoint().display().to_string(),
            format: format!(
                "{}:{:?}",
                launch.engine_config.load.format, launch.engine_config.model.dtype
            ),
            batch_digest: batch_digest(&plan.batch),
            layout: super::published::layout(&launch.engine_config.parallel),
        };

        Ok(Self {
            compiler,
            memory_limit,
            ranks,
            plan,
            shape,
            page,
            calibration: CalibrationBaseline::default(),
            calibrated: false,
            staged: None,
            identity,
            publisher,
            inter_step_pause,
            golden_full_elapsed,
            cublaslt,
        })
    }

    /// Re-measures and settles each sanitizer rank's exact driver-owned NVML bytes (e.g. cuBLASLt
    /// handles/workspaces lazily created on a forward) into `Item::Sanitizer` in parallel across
    /// devices.
    fn settle_sanitizer_memory(&self) {
        let devices: Vec<DeviceId> = self.ranks.iter().map(|rank| rank.device).collect();
        settle_sanitizer_devices(&devices);
    }

    /// Looks up an already-published calibrated Gen 0 `GoldenRef` baseline for this exact epoch
    /// identity and active `batch_digest`, returning `Some(calibration)` when every peer agrees
    /// on a non-empty (`rows > 0`) baseline.
    fn reuse_published_calibration(
        &mut self,
        peers: &Peers,
        require_batch_match: bool,
    ) -> std::result::Result<bool, Failure> {
        let active_digest = batch_digest(&self.plan.batch);
        let local_existing = if self.calibration.rows > 0 {
            self.calibration
        } else if self.ranks.iter().any(|rank| rank.golden_outputs.is_some()) {
            let epoch = self.publisher.epoch();
            match self.publisher.read(epoch) {
                Ok(Some(existing))
                    if self
                        .identity
                        .uncompared(&existing.identity, epoch)
                        .is_none()
                        && (!require_batch_match
                            || existing.identity.batch_digest == active_digest)
                        && existing.calibration.rows > 0 =>
                {
                    existing.calibration
                }
                _ => CalibrationBaseline::default(),
            }
        } else {
            CalibrationBaseline::default()
        };

        let agreed = peers.agree(local_existing, merge_calibration_baselines)?;
        if agreed.rows > 0 {
            self.calibration = agreed;
            self.calibrated = true;
            return Ok(true);
        }
        Ok(false)
    }

    /// Ensures `self.calibration` carries a real `B/2` self-calibration baseline (`rows > 0`)
    /// before publishing an `HSB1` reference, so no successor epoch ever inherits an uncalibrated
    /// `(0.0, 0.0)` predecessor baseline (e.g. after `Succession::Uncompared`, `PublishReference`,
    /// or an `exact_zero` `Verify` path).
    ///
    /// Reuses an already-computed in-session baseline or an already-published calibrated baseline
    /// for this exact epoch identity without re-running `B/2`; otherwise runs
    /// [`Self::ensure_calibrated`] collectively across all peers.
    fn ensure_calibrated_for_publish(&mut self, peers: &Peers) -> std::result::Result<(), Failure> {
        if self.reuse_published_calibration(peers, false)? {
            return Ok(());
        }
        let _ = self.ensure_calibrated(peers)?;
        Ok(())
    }

    /// Publishes pinned Gen 0 `GoldenRef` outputs and a non-empty `B/2 + B/2` self-calibration
    /// baseline on this host's Storage Server for cross-epoch comparison. Skips redundant rewrites
    /// when this exact epoch identity and pinned batch already hold a calibrated publication.
    fn publish(&mut self, peers: &Peers) -> std::result::Result<(), Failure> {
        self.ensure_calibrated_for_publish(peers)?;
        let Some(outputs) = self
            .ranks
            .iter()
            .find_map(|rank| rank.golden_outputs.as_ref())
        else {
            return Ok(());
        };
        let epoch = self.publisher.epoch();
        let active_digest = batch_digest(&self.plan.batch);
        if let Ok(Some(existing)) = self.publisher.read(epoch)
            && self
                .identity
                .uncompared(&existing.identity, epoch)
                .is_none()
            && existing.identity.batch_digest == active_digest
            && existing.calibration.rows > 0
        {
            return Ok(());
        }
        if let Err(error) =
            self.publisher
                .publish(&self.identity, &self.plan.batch, outputs, &self.calibration)
        {
            tracing::warn!(
                error = %format!("{error:#}"),
                "sanitizer did not publish its Gen 0 GoldenRef reference on the host"
            );
        }
        Ok(())
    }

    /// Lazily runs matched-sample `B/2 + B/2` self-calibration (`eps_nat_max`, `eps_nat_mean`) on
    /// pinned Gen 0 `GoldenRef` against the `golden_full` outputs computed during [`Session::load`].
    /// Reuses this epoch's already-published calibrated baseline when the active batch digest
    /// matches verbatim; no-op when this session has already calibrated.
    fn ensure_calibrated(&mut self, peers: &Peers) -> std::result::Result<Duration, Failure> {
        if self.calibrated {
            return Ok(Duration::ZERO);
        }
        if self.reuse_published_calibration(peers, true)? {
            tracing::info!(
                eps_nat_max = self.calibration.eps_nat_max,
                eps_nat_mean = self.calibration.eps_nat_mean,
                rows = self.calibration.rows,
                batch_seq = self.plan.batch.seq,
                "sanitizer reused published pinned Gen 0 GoldenRef B/2 self-calibration"
            );
            return Ok(Duration::ZERO);
        }
        let began = Instant::now();
        let pause = self.inter_step_pause;

        // Matched-sample `B/2 + B/2` half-batches (or `T/2 + T/2` split for `B == 1`) on pinned
        // Gen 0 `GoldenRef`, teacher-forced onto `golden_outputs` so `eps_nat` measures
        // single-step FP / MoE-routing variance at identical token prefixes.
        let mut per_rank_halves: Vec<Vec<Option<SuiteOutputs>>> =
            vec![Vec::with_capacity(self.plan.halves.len()); self.ranks.len()];
        for (half_idx, half_plan) in self.plan.halves.iter().enumerate() {
            let phase = if half_idx == 0 {
                "golden_half_0"
            } else {
                "golden_half_1"
            };
            let half_forced: Vec<Option<SuiteOutputs>> = self
                .ranks
                .iter()
                .map(|rank| {
                    rank.golden_outputs
                        .as_ref()
                        .map(|full| project_forced_for_half(&self.plan.full, half_plan, full))
                })
                .collect();
            let results = run_replay_suites_with_forced(
                &mut self.ranks,
                None,
                half_plan,
                &half_forced,
                phase,
                pause,
                false,
            )
            .map_err(|error| Failure::poisoned(format!("{error:#}")))?;
            for (rank_halves, (outputs, _)) in per_rank_halves.iter_mut().zip(results) {
                rank_halves.push(outputs);
            }
        }
        for rank in &self.ranks {
            let _ = settle_nvml_outside(
                rank.client.as_deref(),
                rank.device,
                "after_golden_calibration",
                self.memory_limit,
            )
            .map_err(|error| Failure::clean(format!("{error:#}")))?;
        }

        let assembled_halves: Vec<Option<SuiteOutputs>> = per_rank_halves
            .iter()
            .map(|halves| self.plan.reassemble_halves(halves))
            .collect();
        let refs: Vec<Option<&SuiteOutputs>> = self
            .ranks
            .iter()
            .map(|rank| rank.golden_outputs.as_ref())
            .collect();
        let tally = GateTally::of(&self.plan.full, &refs, &assembled_halves);
        let calibration = peers.agree(tally, |parts| {
            let mut iter = parts.into_iter();
            let mut merged = iter.next().unwrap_or_default();
            for later in iter {
                merged.merge(later);
            }
            merged.into_calibration()
        })?;
        if calibration.non_finite_rows > 0
            || !calibration.eps_nat_max.is_finite()
            || !calibration.eps_nat_mean.is_finite()
        {
            return Err(Failure::poisoned(format!(
                "GoldenRef B/2 self-calibration produced non-finite logits ({} non-finite rows)",
                calibration.non_finite_rows
            )));
        }
        self.calibration = calibration;
        self.calibrated = true;
        let elapsed = began.elapsed();
        tracing::info!(
            eps_nat_max = calibration.eps_nat_max,
            eps_nat_mean = calibration.eps_nat_mean,
            rows = calibration.rows,
            elapsed_ms = elapsed.as_millis() as u64,
            "sanitizer completed pinned Gen 0 GoldenRef B/2 self-calibration"
        );
        Ok(elapsed)
    }

    /// Verifies candidate generation `generation` (`stated`) directly against pinned Gen 0
    /// `GoldenRef` (`golden`) using `PoisonPool` (`0x7FC0_0000`) and matched-sample `B/2`
    /// self-calibrated [`evaluate_gate`].
    ///
    /// Per-operator `compare_operators` runs ONLY offline after a `NumericGate` refusal.
    fn verify(
        &mut self,
        generation: u64,
        (stated, golden): (&GraphOptions, &GraphOptions),
        tolerance: f64,
        inter_step_pause: Duration,
        (peers, engine): (&Peers, &SanitizerIpc),
    ) -> std::result::Result<VerifyOutcome, Failure> {
        let verify_began = Instant::now();
        let (stated, golden) = (&judged(stated), &judged(golden));
        let built = self.build(generation, (stated, golden));
        let build_ms = verify_began.elapsed().as_millis() as u64;

        let local = match &built {
            Ok(build) => Built {
                failure: None,
                changed: build
                    .candidates
                    .iter()
                    .any(|candidate| !candidate.changed.is_empty()),
                opens: build
                    .candidates
                    .iter()
                    .map(|candidate| candidate.opens)
                    .sum(),
            },
            Err(failure) => Built {
                failure: Some((failure.reason.clone(), failure.poisoned)),
                ..Built::default()
            },
        };
        let decided = peers.agree(local, Built::decide)?;
        let (build, decided) = match (built, decided) {
            (Ok(build), Ok(decided)) => (build, decided),
            (built, Err((reason, poisoned))) => {
                if let Ok(build) = built {
                    self.give_back(build.candidates)?;
                }
                return Err(Failure {
                    reason,
                    poisoned,
                    agreed: true,
                });
            }
            (Err(failure), Ok(_)) => return Err(failure),
        };

        engine
            .send(&SanitizerFrame::Executing)
            .map_err(|error| Failure::poisoned(format!("telling the engine: {error:#}")))?;
        let began = Instant::now();
        self.staged = Some(StagedCandidate {
            generation,
            candidates: build.candidates,
            outputs: Vec::new(),
            worst: None,
        });

        let pause = self.inter_step_pause.max(inter_step_pause);
        let metrics = self.compare_staged(tolerance, pause, peers)?;
        let verdict = evaluate_gate(&metrics, tolerance);

        // Demoted per-operator diagnostic: runs ONLY offline after a NumericGate refusal (and
        // never when admitted, so cross-operator fusions like Qwen3.6 `route_lin` pass naturally).
        let operator_began = Instant::now();
        let operator = if matches!(verdict, Verdict::Refused(_))
            && metrics.poison_tampered_bytes == 0
            && decided.changed
        {
            if let Some(mut staged) = self.staged.take() {
                let diag = self.compare_operators_offline(&mut staged, peers);
                self.staged = Some(staged);
                diag?
            } else {
                None
            }
        } else {
            None
        };
        let operator_ms = operator_began.elapsed().as_millis() as u64;
        let forward_ms = began.elapsed().as_millis() as u64;
        self.publish(peers)?;
        self.settle_sanitizer_memory();

        let agreement_began = Instant::now();
        let staged = self
            .staged
            .as_ref()
            .map_or(&[][..], |staged| &staged.outputs[..]);
        let local = (
            staged
                .iter()
                .flatten()
                .next()
                .map(|suite| agreement(std::iter::once(suite))),
            self.ranks
                .iter()
                .find_map(|rank| rank.golden_outputs.as_ref())
                .map(|suite| agreement(std::iter::once(suite))),
        );
        let ((chosen, candidates_top), (baseline_chosen, baseline_candidates)) =
            peers.agree(local, |parts| {
                let (candidate, baseline): (Vec<_>, Vec<_>) = parts.into_iter().unzip();
                (
                    candidate.into_iter().flatten().next().unwrap_or_default(),
                    baseline.into_iter().flatten().next().unwrap_or_default(),
                )
            })?;
        tracing::info!(
            generation,
            build_ms,
            forward_ms,
            operator_ms,
            agreement_ms = agreement_began.elapsed().as_millis() as u64,
            "sanitizer finished verifying a candidate generation"
        );
        Ok(VerifyOutcome {
            metrics,
            operator,
            verdict,
            chosen,
            candidates: candidates_top,
            baseline_chosen,
            baseline_candidates,
            forward_ms,
            opens: decided.opens,
        })
    }

    fn build(
        &mut self,
        generation: u64,
        (stated, golden): (&GraphOptions, &GraphOptions),
    ) -> std::result::Result<Build, Failure> {
        self.discard_staged()?;
        let sources = Arc::new(
            crate::modules::sources(&stated.builtins, stated.package.as_ref(), None)
                .map_err(|error| Failure::clean(format!("reading kernel sources: {error}")))?,
        );
        let kernels_only = same_model_options(stated, golden)
            && same_modules(stated, golden)
                .map_err(|error| Failure::clean(format!("comparing modules: {error:#}")))?;

        let candidates = match kernels_only {
            true => self.replaced(generation, &sources)?,
            false => self.remodeled(generation, (&sources, stated))?,
        };
        Ok(Build { candidates })
    }

    fn give_back(&self, candidates: Vec<Candidate>) -> std::result::Result<(), Failure> {
        self.release_candidates(candidates, true, "release_candidate_activation_region")
    }

    /// Releases a batch of candidate replacements on every rank in the mandatory drop-before-forget
    /// order: candidate `(runner, model, region)` are dropped first so every tensor lease over
    /// ephemeral candidate weight storage is gone before `forget_weights` triggers VMM flush/free.
    fn release_candidates(
        &self,
        candidates: Vec<Candidate>,
        abandon: bool,
        phase: &str,
    ) -> std::result::Result<(), Failure> {
        let mut released_devices = Vec::new();
        for (rank, candidate) in self.ranks.iter().zip(candidates) {
            let had_region = release_candidate_replacement(candidate.replacement, |order| {
                forget_weights(rank, weights_beside(&order, &rank.golden_weights))
            })?;
            if had_region {
                released_devices.push((rank.client.as_deref(), rank.device));
            }
            if abandon {
                rank.store.abandon();
            }
            rank.store.release_tables();
        }
        self.release_unused();
        for (client, device) in released_devices {
            let _ = settle_nvml_outside(client, device, phase, self.memory_limit);
        }
        Ok(())
    }

    fn compare_staged(
        &mut self,
        tolerance: f64,
        pause: Duration,
        peers: &Peers,
    ) -> std::result::Result<GateMetrics, Failure> {
        let Some(mut staged) = self.staged.take() else {
            return Err(Failure::clean("no candidate is staged"));
        };
        let suite_began = Instant::now();
        let results = run_replay_suites(
            &mut self.ranks,
            Some(&mut staged.candidates),
            &self.plan.full,
            None,
            "candidate_full",
            pause,
            true,
        )
        .map_err(|error| Failure::poisoned(format!("{error:#}")));
        let suite_ms = suite_began.elapsed().as_millis() as u64;
        let results = match results {
            Ok(results) => results,
            Err(failure) => {
                self.staged = Some(staged);
                return Err(failure);
            }
        };

        let mut outputs = Vec::with_capacity(results.len());
        let mut local_poison: Vec<Option<PoisonTampering>> = Vec::with_capacity(results.len());
        for (suite, tampering) in results {
            outputs.push(suite);
            local_poison.push(tampering);
        }

        let tally_began = Instant::now();
        let references: Vec<Option<&SuiteOutputs>> = self
            .ranks
            .iter()
            .map(|rank| rank.golden_outputs.as_ref())
            .collect();
        let mut tally = GateTally::of(&self.plan.full, &references, &outputs);
        for tampering in local_poison {
            tally.record_poison(tampering);
        }

        let agreed_tally = match peers.agree(tally, |parts| {
            let mut iter = parts.into_iter();
            let mut merged = iter.next().unwrap_or_default();
            for later in iter {
                merged.merge(later);
            }
            merged
        }) {
            Ok(merged) => merged,
            Err(failure) => {
                self.staged = Some(staged);
                return Err(failure);
            }
        };
        let tally_ms = tally_began.elapsed().as_millis() as u64;

        // Mathematically equivalent lazy `B/2` self-calibration: when every hard gate passed and
        // every scored row matched with exact zero divergence (`d_max == 0.0`, `d_mean == 0.0`,
        // `flips == 0`), `0.0 <= tolerance * max(eps_nat, 1e-4)` holds for every `eps_nat >= 0`.
        // Whenever any divergence or gate fault exists, run full `B/2` self-calibration on pinned
        // Gen 0 `GoldenRef` and apply exact `tolerance`.
        let exact_zero = agreed_tally.is_exact_zero_match(false);
        let calibration_ms = if exact_zero {
            0
        } else {
            match self.ensure_calibrated(peers) {
                Ok(elapsed) => elapsed.as_millis() as u64,
                Err(failure) => {
                    self.staged = Some(staged);
                    return Err(failure);
                }
            }
        };
        let metrics = agreed_tally.into_metrics(self.calibration, tolerance);
        tracing::info!(
            generation = staged.generation,
            suite_ms,
            tally_ms,
            calibration_ms,
            calibration_skipped = exact_zero,
            rows = metrics.rows,
            d_max = metrics.d_max,
            eps_nat_max = metrics.eps_nat_max,
            "sanitizer compared candidate replay against pinned Gen 0 GoldenRef"
        );
        staged.outputs = outputs;
        staged.worst = metrics
            .worst_step
            .as_ref()
            .map(|(index, _, js)| (*index, *js));
        self.staged = Some(staged);
        Ok(metrics)
    }

    fn replaced(
        &mut self,
        generation: u64,
        sources: &Arc<ops::compute::Sources>,
    ) -> std::result::Result<Vec<Candidate>, Failure> {
        let compiler = Arc::clone(&self.compiler);
        let memory_limit = self.memory_limit;
        let outcomes = std::thread::scope(|scope| {
            let handles: Vec<_> = self
                .ranks
                .iter_mut()
                .enumerate()
                .map(|(index, rank)| {
                    let compiler = Arc::clone(&compiler);
                    let sources = Arc::clone(sources);
                    spawn_rank(
                        scope,
                        index,
                        move || -> std::result::Result<Candidate, Failure> {
                            rank.watch.phase("compiling and loading replaced modules");
                            let golden_keys = crate::modules::kernels::module_keys(&rank.keys)
                                .map_err(|error| {
                                    Failure::clean(format!("reading GoldenRef keys: {error:#}"))
                                })?;
                            let next = rank.kernels.next(generation).with_sources(sources);
                            let replaced = next.replaced(&golden_keys).map_err(|error| {
                                Failure::clean(format!("keying candidate modules: {error}"))
                            })?;
                            let missing: BTreeSet<builder::Key> = replaced
                                .values()
                                .filter(|key| rank.kernels.module(key).is_none())
                                .cloned()
                                .collect();
                            let loaded = compile_and_load(&compiler, rank.device, &missing)?;
                            let _ = settle_nvml_outside(
                                rank.client.as_deref(),
                                rank.device,
                                "load_replaced_modules",
                                memory_limit,
                            )
                            .map_err(|error| Failure::clean(format!("{error:#}")))?;
                            let launched = crate::process::updates::generation::sourced_modules(
                                &golden_keys,
                                &replaced,
                            );
                            let superseded: Vec<&builder::Key> =
                                golden_keys.difference(&launched).collect();
                            Ok(Candidate {
                                kernels: Arc::new(
                                    next.without_modules(superseded.iter().copied())
                                        .with_modules(loaded),
                                ),
                                changed: replaced_paths(&rank.keys, &replaced),
                                replacement: None,
                                opens: 0,
                            })
                        },
                    )
                })
                .collect();
            handles
                .into_iter()
                .enumerate()
                .map(|(index, spawned)| match spawned {
                    Ok(handle) => handle.join().unwrap_or_else(|_| {
                        Err(Failure::poisoned(format!(
                            "replacing kernels on sanitizer rank {index} panicked"
                        )))
                    }),
                    Err(error) => Err(Failure::poisoned(format!(
                        "starting sanitizer rank {index}'s thread: {error}"
                    ))),
                })
                .collect()
        });
        collect_rank_results(outcomes)
    }

    fn remodeled(
        &mut self,
        generation: u64,
        (sources, stated): (&Arc<ops::compute::Sources>, &GraphOptions),
    ) -> std::result::Result<Vec<Candidate>, Failure> {
        let given_back = |ranks: &[GoldenRank]| {
            for rank in ranks {
                rank.store.abandon();
                rank.store.release_tables();
            }
        };
        let compiler = Arc::clone(&self.compiler);
        let memory_limit = self.memory_limit;
        let buckets = &self.plan.full.buckets;

        let outcomes: Vec<std::result::Result<Candidate, Failure>> = std::thread::scope(|scope| {
            let handles: Vec<_> = self
                .ranks
                .iter_mut()
                .enumerate()
                .map(|(index, rank)| {
                    let compiler = Arc::clone(&compiler);
                    spawn_rank(scope, index, move || {
                        remodel_rank(
                            &compiler,
                            buckets,
                            (&*rank, index),
                            generation,
                            (sources, stated),
                            memory_limit,
                        )
                    })
                })
                .collect();
            handles
                .into_iter()
                .enumerate()
                .map(|(index, spawned)| match spawned {
                    Ok(handle) => handle.join().unwrap_or_else(|_| {
                        Err(Failure::poisoned(format!(
                            "remodeling sanitizer rank {index} panicked"
                        )))
                    }),
                    Err(error) => Err(Failure::poisoned(format!(
                        "starting sanitizer rank {index}'s thread: {error}"
                    ))),
                })
                .collect()
        });
        let mut outcomes = outcomes;
        if outcomes.iter().any(Result::is_err) {
            let mut released_devices = Vec::new();
            for (rank, outcome) in self.ranks.iter().zip(&mut outcomes) {
                match outcome {
                    Ok(candidate) => {
                        let had_region =
                            release_candidate_replacement(candidate.replacement.take(), |order| {
                                forget_weights(rank, weights_beside(&order, &rank.golden_weights))
                            })?;
                        if had_region {
                            released_devices.push((rank.client.as_deref(), rank.device));
                        }
                    }
                    Err(_) => {
                        let partial = rank.store.abandon();
                        if !partial.is_empty() {
                            forget_weights(rank, weights_beside(&partial, &rank.golden_weights))?;
                        }
                    }
                }
            }
            let failure = collect_rank_results(outcomes)
                .err()
                .unwrap_or_else(|| Failure::clean("remodeling failed"));
            let _ = platform::reclaim::flush();
            for (client, device) in released_devices {
                let _ = settle_nvml_outside(
                    client,
                    device,
                    "abort_remodel_activation_region",
                    memory_limit,
                );
            }
            given_back(&self.ranks);
            return Err(failure);
        }
        collect_rank_results(outcomes)
    }

    /// Post-rejection offline per-operator diagnostic: called ONLY after `evaluate_gate` returned
    /// `Verdict::Refused`. Allocates exact diagnostic memory through `ledger` on demand and
    /// releases it immediately after the diagnostic finishes.
    fn compare_operators_offline(
        &mut self,
        staged: &mut StagedCandidate,
        peers: &Peers,
    ) -> std::result::Result<Option<OperatorCheck>, Failure> {
        let Some((step, _)) = staged.worst else {
            return Ok(None);
        };
        let changed: BTreeSet<String> = staged
            .candidates
            .iter()
            .flat_map(|candidate| candidate.changed.iter().cloned())
            .collect();
        let changed = peers.agree(changed, |parts| {
            parts.into_iter().flatten().collect::<BTreeSet<String>>()
        })?;
        if changed.is_empty() {
            return Ok(None);
        }
        let mut check = OperatorCheck {
            step: self
                .plan
                .full
                .steps
                .get(step)
                .map_or_else(String::new, |step| step.label.clone()),
            changed: changed.into_iter().collect(),
            ..OperatorCheck::default()
        };

        let compiler = Arc::clone(&self.compiler);
        let load_outcomes = std::thread::scope(|scope| {
            let handles: Vec<_> = self
                .ranks
                .iter_mut()
                .enumerate()
                .map(|(index, rank)| {
                    let compiler = Arc::clone(&compiler);
                    spawn_rank(scope, index, move || -> std::result::Result<(), Failure> {
                        if rank.differences {
                            return Ok(());
                        }
                        rank.watch.phase("loading offline diagnostic kernels");
                        let layouts = Forward::graphs(&rank.runner).written_layouts();
                        let keys: Keys = ops::comparison::profile_difference(
                            Arc::clone(&rank.kernels),
                            rank.model.packages(),
                            &layouts,
                        )
                        .into_iter()
                        .collect();
                        let wanted = crate::modules::kernels::module_keys(&keys)
                            .map_err(|error| Failure::clean(format!("{error:#}")))?;
                        let missing: BTreeSet<builder::Key> = wanted
                            .into_iter()
                            .filter(|key| rank.kernels.module(key).is_none())
                            .collect();
                        if !missing.is_empty() {
                            let loaded = compile_and_load(&compiler, rank.device, &missing)?;
                            rank.kernels = Arc::new(
                                rank.kernels
                                    .next(rank.kernels.number())
                                    .with_modules(loaded),
                            );
                        }
                        rank.differences = true;
                        Ok(())
                    })
                })
                .collect();
            handles
                .into_iter()
                .enumerate()
                .map(|(index, spawned)| match spawned {
                    Ok(handle) => handle.join().unwrap_or_else(|_| {
                        Err(Failure::poisoned(format!(
                            "loading offline diagnostic kernels on rank {index} panicked"
                        )))
                    }),
                    Err(error) => Err(Failure::poisoned(format!(
                        "starting sanitizer rank {index}'s thread: {error}"
                    ))),
                })
                .collect()
        });
        let loaded = collect_rank_results(load_outcomes)
            .err()
            .map(|failure| failure.reason);
        let refused = peers.agree(loaded, |parts| parts.into_iter().flatten().next())?;
        if let Some(reason) = refused {
            check.refused = Some(reason);
            return Ok(Some(check));
        }

        let plan = &self.plan.full;
        let slots = &plan.active_slots;
        let memory_limit = self.memory_limit;
        let results: Vec<Result<ops::Compared>> = std::thread::scope(|scope| {
            let handles: Vec<_> = self
                .ranks
                .iter_mut()
                .zip(staged.candidates.iter_mut())
                .enumerate()
                .map(|(index, (rank, candidate))| {
                    let slots = &slots;
                    spawn_rank(scope, index, move || {
                        compare_rank_offline(rank, candidate, plan, (step, slots), memory_limit)
                    })
                })
                .collect();
            handles
                .into_iter()
                .enumerate()
                .map(|(index, spawned)| match spawned {
                    Ok(handle) => handle
                        .join()
                        .unwrap_or_else(|_| Err(anyhow!("offline operator diagnostic panicked"))),
                    Err(error) => Err(anyhow!("starting sanitizer rank {index}'s thread: {error}")),
                })
                .collect()
        });
        let local: Vec<RankCompared> = results
            .into_iter()
            .map(|result| {
                result
                    .map(|compared| (compared.calls, f64::from(compared.largest), compared.worst))
                    .map_err(|error| format!("{error:#}"))
            })
            .collect();
        let (calls, largest, worst, refused) = peers.agree(local, |parts| {
            let mut merged = OperatorCheck::default();
            for result in parts.into_iter().flatten() {
                match result {
                    Ok((calls, largest, worst)) => {
                        merged.calls += calls;
                        let worse =
                            largest.is_nan() || largest > merged.largest || merged.worst.is_none();
                        if !merged.largest.is_nan() && worse && worst.is_some() {
                            merged.largest = largest;
                            merged.worst = worst;
                        }
                    }
                    Err(reason) => {
                        merged.refused = Some(reason);
                        break;
                    }
                }
            }
            (merged.calls, merged.largest, merged.worst, merged.refused)
        })?;
        check.calls = calls;
        check.largest = largest;
        check.worst = worst;
        check.refused = refused;
        Ok(Some(check))
    }

    /// Commits a verified generation while keeping Gen 0 `GoldenRef` permanently pinned.
    /// Compares this epoch against its predecessor epoch's published `GoldenRef` reference on the
    /// exact same real `ReplayBatch` using matched-sample `B/2` self-calibrated [`evaluate_gate`].
    ///
    /// When the checkpoint or weight format changed, reports `Succession::Uncompared` so the new
    /// epoch rebuilds its own Gen 0 `GoldenRef`.
    fn succeed(
        &mut self,
        predecessor: u64,
        tolerance: f64,
        peers: &Peers,
    ) -> std::result::Result<Succession, Failure> {
        #[derive(Clone, Serialize, Deserialize)]
        enum LocalReference {
            /// This host holds a compatible published `GoldenRef` for `predecessor`; carries only
            /// the tiny teacher-forcing skeleton (`chosen`/`futures`/`lengths`, empty `logits`)
            /// to broadcast to newly-joined peer hosts (e.g., `r1` during `TP4(r0) -> TP8(r0+r1)`).
            Found(SuiteOutputs),
            /// This host read a published reference whose checkpoint, format, or replay batch
            /// changed (or failed to read storage), requiring a fresh `GoldenRef`.
            Incompatible(String),
            /// Predecessor published no reference on this host (expected on newly-joined hosts in
            /// cross-host expansion; only causes `Uncompared` if NO participating host has one).
            Missing(String),
            /// No rank on this host computes logits.
            NoLogits,
        }

        let read_began = Instant::now();
        let computes_logits = self.ranks.iter().any(|rank| rank.golden_outputs.is_some());
        let mut published = None;
        let mut narrowed_note: Option<String> = None;
        let local_ref = if !computes_logits {
            LocalReference::NoLogits
        } else {
            match self.publisher.read(predecessor) {
                Ok(Some(mut read_pub)) => {
                    let compat = match self.identity.uncompared(&read_pub.identity, predecessor) {
                        None => Ok(()),
                        Some(reason) => {
                            // When checkpoint and weight format match, and a tighter successor
                            // layout (e.g. `TP4 -> TP2` or `TP4 -> TP8` under `memory_limit = 2GiB`)
                            // narrowed only the row count to a verbatim prefix `0..k` of the
                            // predecessor's batch, project the predecessor's scored logits and
                            // teacher-forcing outputs onto those exact `k` rows instead of
                            // skipping cross-epoch `NumericGate` verification.
                            if self.identity.checkpoint == read_pub.identity.checkpoint
                                && self.identity.format == read_pub.identity.format
                                && is_verbatim_row_prefix(&self.plan.batch, &read_pub.batch)
                                && let Some(projected) = project_published_row_prefix(
                                    &read_pub.batch,
                                    &read_pub.outputs,
                                    &self.plan.full,
                                    &self.shape,
                                    self.page,
                                )
                            {
                                narrowed_note = Some(format!(
                                    "narrowed replay batch from {} to {} verbatim rows within \
                                     sanitizer_config.memory_limit",
                                    read_pub.batch.rows.len(),
                                    self.plan.batch.rows.len()
                                ));
                                read_pub.outputs = projected;
                                Ok(())
                            } else {
                                Err(reason)
                            }
                        }
                    };
                    match compat {
                        Err(reason) => LocalReference::Incompatible(reason),
                        Ok(()) => {
                            let skeleton = SuiteOutputs {
                                steps: read_pub
                                    .outputs
                                    .steps
                                    .iter()
                                    .map(|step| StepOutputs {
                                        chosen: step.chosen.clone(),
                                        logits: Vec::new(),
                                        rows: step.rows,
                                        scored: step.scored,
                                        futures: step.futures.clone(),
                                        lengths: step.lengths.clone(),
                                    })
                                    .collect(),
                            };
                            published = Some(read_pub);
                            LocalReference::Found(skeleton)
                        }
                    }
                }
                Ok(None) => LocalReference::Missing(format!(
                    "epoch {predecessor} published no sanitizer reference on the host of rank {}",
                    self.ranks[0].model_runner.rank()
                )),
                Err(error) => LocalReference::Incompatible(format!(
                    "epoch {predecessor}'s sanitizer reference on the host of rank {} could not \
                     be read: {error:#}",
                    self.ranks[0].model_runner.rank()
                )),
            }
        };

        let agreed_forced: std::result::Result<SuiteOutputs, String> =
            peers.agree(local_ref, |parts| {
                let mut found = None;
                let mut first_missing = None;
                for part in parts {
                    match part {
                        LocalReference::Incompatible(reason) => return Err(reason),
                        LocalReference::Found(skeleton) if found.is_none() => {
                            found = Some(skeleton);
                        }
                        LocalReference::Found(_) => {}
                        LocalReference::Missing(reason) if first_missing.is_none() => {
                            first_missing = Some(reason);
                        }
                        LocalReference::Missing(_) | LocalReference::NoLogits => {}
                    }
                }
                if let Some(skeleton) = found {
                    Ok(skeleton)
                } else if let Some(reason) = first_missing {
                    Err(reason)
                } else {
                    Err("no rank of the sanitizer computes logits".to_owned())
                }
            })?;
        let forced_skeleton = match agreed_forced {
            Ok(skeleton) => skeleton,
            Err(reason) => {
                self.publish(peers)?;
                return Ok(Succession::Uncompared(reason));
            }
        };

        let read_ms = read_began.elapsed().as_millis() as u64;
        let baseline_outputs = published.as_ref().map(|published| &published.outputs);
        let pred_calibration = published.as_ref().map(|published| published.calibration);

        // If every rank's already-computed free-running `golden_full` chose the exact same next
        // inputs as the predecessor on every feeding scored step, a forced re-run would feed the
        // identical inputs at every step and can be skipped without altering any comparison or
        // losing bystander `PoisonPool` verification (already checked on `golden_full`).
        let local_needs_rerun = self.ranks.iter().any(|rank| {
            rank.golden_outputs
                .as_ref()
                .is_some_and(|own| needs_forced_rerun(&self.plan.full, &forced_skeleton, own))
        });
        let rerun = peers.agree(local_needs_rerun, |parts| {
            parts.into_iter().any(|needed| needed)
        })?;

        let suite_began = Instant::now();
        let forced_results = if rerun {
            let pause = self.inter_step_pause;
            Some(
                run_replay_suites(
                    &mut self.ranks,
                    None,
                    &self.plan.full,
                    Some(&forced_skeleton),
                    "succeed_cross_epoch",
                    pause,
                    true,
                )
                .map_err(|error| {
                    Failure::poisoned(format!(
                        "running cross-epoch sanitizer replay against epoch {predecessor}: \
                         {error:#}"
                    ))
                })?,
            )
        } else {
            None
        };
        let suite_ms = suite_began.elapsed().as_millis() as u64;

        let tally_began = Instant::now();
        let baselines: Vec<Option<&SuiteOutputs>> = self
            .ranks
            .iter()
            .map(|rank| baseline_outputs.filter(|_| rank.golden_outputs.is_some()))
            .collect();
        let tally = match forced_results {
            Some(results) => {
                let mut outputs = Vec::with_capacity(results.len());
                let mut local_poison = Vec::with_capacity(results.len());
                for (suite, tampering) in results {
                    outputs.push(suite);
                    local_poison.push(tampering);
                }
                let mut tally = GateTally::of(&self.plan.full, &baselines, &outputs);
                for tampering in local_poison {
                    tally.record_poison(tampering);
                }
                tally
            }
            None => {
                let own: Vec<Option<&SuiteOutputs>> = self
                    .ranks
                    .iter()
                    .map(|rank| rank.golden_outputs.as_ref())
                    .collect();
                let mut tally = GateTally::of_refs(&self.plan.full, &baselines, &own);
                for rank in &self.ranks {
                    tally.record_poison(rank.golden_poison.clone());
                }
                tally
            }
        };
        let layout_note = published
            .as_ref()
            .and_then(|published| self.identity.reordered(&published.identity, predecessor));
        let reordered = match (layout_note, narrowed_note) {
            (Some(layout), Some(narrowed)) => Some(format!("{layout}; {narrowed}")),
            (Some(layout), None) => Some(layout),
            (None, Some(narrowed)) => Some(narrowed),
            (None, None) => None,
        };
        let local_pred_cal = pred_calibration.unwrap_or_default();

        let (merged_tally, reordered, pred_cal) =
            peers.agree((tally, reordered, local_pred_cal), |parts| {
                let mut tallies = Vec::with_capacity(parts.len());
                let mut reordered_note = None;
                let mut cals = Vec::with_capacity(parts.len());
                for (t, r, c) in parts {
                    tallies.push(t);
                    if reordered_note.is_none() {
                        reordered_note = r;
                    }
                    cals.push(c);
                }
                let cal = merge_calibration_baselines(cals);
                let mut iter = tallies.into_iter();
                let mut merged = iter.next().unwrap_or_default();
                for later in iter {
                    merged.merge(later);
                }
                (merged, reordered_note, cal)
            })?;
        let tally_ms = tally_began.elapsed().as_millis() as u64;

        // Mathematically equivalent lazy `B/2` self-calibration: on a same-layout successor whose
        // logits match predecessor with exact zero divergence (`d_max == 0.0`, `d_mean == 0.0`,
        // `flips == 0`) and all hard gates green, skip the redundant 10-step `B/2` pass and inherit
        // `pred_cal` when publishing this epoch's `HSB1` reference (preserving the baseline for any
        // subsequent cross-layout epoch). Whenever any divergence or layout change exists, run full
        // `B/2` self-calibration on the target and merge `max(prev, target)` without relaxing
        // `tolerance`.
        let exact_zero = merged_tally.is_exact_zero_match(reordered.is_some());
        let (calibration_ms, effective_cal) = if exact_zero {
            if pred_cal.rows > 0 {
                self.calibration = pred_cal;
            }
            (0_u64, self.calibration)
        } else {
            let cal_elapsed = self.ensure_calibrated(peers)?;
            let target_cal = self.calibration;
            let merged_cal = CalibrationBaseline {
                eps_nat_max: pred_cal.eps_nat_max.max(target_cal.eps_nat_max),
                eps_nat_mean: pred_cal.eps_nat_mean.max(target_cal.eps_nat_mean),
                rows: pred_cal.rows.max(target_cal.rows),
                non_finite_rows: pred_cal.non_finite_rows + target_cal.non_finite_rows,
            };
            (cal_elapsed.as_millis() as u64, merged_cal)
        };
        let metrics = merged_tally.into_metrics(effective_cal, tolerance);
        self.publish(peers)?;
        tracing::info!(
            predecessor,
            read_ms,
            suite_ms,
            tally_ms,
            calibration_ms,
            calibration_skipped = exact_zero,
            reused_baseline = !rerun,
            rows = metrics.rows,
            d_max = metrics.d_max,
            eps_nat_max = metrics.eps_nat_max,
            "sanitizer compared its Gen 0 GoldenRef against its predecessor"
        );
        let verdict = evaluate_gate(&metrics, tolerance);
        Ok(Succession::Judged {
            metrics: Box::new(metrics),
            verdict,
            reordered,
        })
    }

    fn discard_staged(&mut self) -> std::result::Result<(), Failure> {
        if let Some(staged) = self.staged.take() {
            self.release_candidates(staged.candidates, false, "discard_staged_activation_region")?;
        }
        Ok(())
    }

    fn release_unused(&self) {
        let unloaded = self.compiler.release_unused_images();
        let released_modules = crate::modules::release_unused_modules();
        if let Err(error) = platform::reclaim::flush() {
            tracing::warn!(%error, "sanitizer released modules were not reclaimed");
        }
        tracing::info!(
            unloaded,
            released_modules,
            "sanitizer released unused intermediate modules"
        );
    }

    /// Performs orderly userspace teardown of every rank's GPU resources so the NVIDIA driver
    /// does not perform a blocking bulk process-exit teardown of CUDA contexts, NVLS
    /// communicators, and imported VMM mappings while live serving runs.
    ///
    /// When `poisoned` is true (a rank suffered a sticky hardware GPU fault), skips collective
    /// `ncclCommDestroy` so teardown cannot hang on a faulted context, while still releasing
    /// outside-quota ledger reservations cleanly.
    fn teardown(mut self, poisoned: bool) {
        let began = Instant::now();
        let _ = self.discard_staged();
        let ranks = std::mem::take(&mut self.ranks);
        let memory_limit = self.memory_limit;

        // Tear down all ranks in parallel because `UnionMember::release` and `ops::Group::destroy`
        // (`ncclCommDestroy`) are collective across ranks.
        let pending =
            std::sync::Mutex::new(ranks.into_iter().collect::<std::collections::VecDeque<_>>());
        let tear_one = |mut rank: GoldenRank| {
            let device = rank.device;
            if !poisoned {
                let _ = rank.stream.synchronize();
            }
            let member = rank.runner.leave_union();
            let groups = rank.runner.groups();

            // Drop runner, model, cache, and activation region before destroying
            // communicators so every tensor/graph lease is gone first.
            drop(rank.runner);
            drop(rank.model);
            drop(rank.cache);
            drop(rank.region);
            drop(rank.readback);
            drop(rank.store);

            if !poisoned {
                if let Some(member) = member
                    && let Err(error) = member.release()
                {
                    tracing::warn!(
                        device = device.0,
                        %error,
                        "sanitizer expert transport was not released cleanly"
                    );
                }
                for group in groups {
                    if let Some(group) = Arc::into_inner(group)
                        && let Err(error) = group.destroy()
                    {
                        tracing::warn!(
                            device = device.0,
                            %error,
                            "sanitizer communicator destroy failed"
                        );
                    }
                }
            } else {
                drop(member);
                drop(groups);
            }
            drop(rank.stream);
            let _ = reserve_outside(rank.client.as_deref(), device, 0, memory_limit);
            drop(rank.client);
        };
        std::thread::scope(|scope| {
            let count = service::lock(&pending).len();
            let mut handles = Vec::with_capacity(count);
            for index in 0..count {
                let pending = &pending;
                let tear_one = &tear_one;
                match spawn_rank(scope, index, move || {
                    if let Some(rank) = service::lock(pending).pop_front() {
                        tear_one(rank);
                    }
                }) {
                    Ok(handle) => handles.push(handle),
                    Err(error) => {
                        tracing::warn!(
                            rank = index,
                            %error,
                            "spawning sanitizer teardown thread failed; tearing down inline"
                        );
                    }
                }
            }
            while let Some(rank) = service::lock(&pending).pop_front() {
                tear_one(rank);
            }
            for handle in handles {
                let _ = handle.join();
            }
        });

        let _ = self.compiler.release_unused_images();
        let _ = crate::modules::release_unused_modules();
        if let Some(cublaslt) = self.cublaslt.take() {
            cublaslt.shutdown(poisoned);
        }
        if !poisoned {
            // Execute all queued VMM unmaps cleanly in userspace BEFORE primary context reset.
            if let Err(error) = platform::reclaim::flush() {
                tracing::warn!(%error, "sanitizer reclaim flush failed during orderly teardown");
            }
        }
        if !poisoned {
            platform::reclaim::begin_discard();
            // SAFETY: all rank threads have joined, all streams synchronized, all runners/stores/
            // communicators dropped, and all deferred unmaps flushed.
            if let Err(error) = unsafe { platform::PrimaryContext::reset_all() } {
                tracing::warn!(%error, "sanitizer primary context reset failed during teardown");
            }
        }
        tracing::info!(
            poisoned,
            elapsed_ms = began.elapsed().as_millis() as u64,
            "sanitizer completed orderly userspace teardown"
        );
    }
}

type CandidateReplacement<M, R, G> = (M, R, Option<G>, Vec<(weights::WeightKey, bool)>);

/// Enforces the mandatory drop-before-forget order for candidate replacements: `(runner, model,
/// region)` are dropped completely before `forget` receives the weight list so every tensor lease
/// over ephemeral candidate weight storage is gone before VMM flush and free. Returns whether the
/// replacement held a dedicated activation region.
fn release_candidate_replacement<M, R, G>(
    replacement: Option<CandidateReplacement<M, R, G>>,
    forget: impl FnOnce(Vec<(weights::WeightKey, bool)>) -> std::result::Result<(), Failure>,
) -> std::result::Result<bool, Failure> {
    let Some((model, runner, region, order)) = replacement else {
        return Ok(false);
    };
    let had_region = region.is_some();
    drop((runner, model, region));
    forget(order)?;
    Ok(had_region)
}

fn weights_beside(
    order: &[(weights::WeightKey, bool)],
    kept: &[(weights::WeightKey, bool)],
) -> Vec<weights::WeightKey> {
    let mut seen: HashSet<&weights::WeightKey> = kept
        .iter()
        .filter(|(_, writable)| !*writable)
        .map(|(key, _)| key)
        .collect();
    order
        .iter()
        .filter(|(key, writable)| !*writable && seen.insert(key))
        .map(|(key, _)| key.clone())
        .collect()
}

fn forget_weights(
    rank: &GoldenRank,
    weights: Vec<weights::WeightKey>,
) -> std::result::Result<(), Failure> {
    if weights.is_empty() {
        return Ok(());
    }
    let count = weights.len();
    rank.store.forget(&weights).map_err(|error| {
        Failure::poisoned(format!(
            "giving back {count} weights on {}: {error}",
            rank.device
        ))
    })?;
    Ok(())
}

fn compile_and_load(
    compiler: &crate::modules::kernels::Compiler,
    device: DeviceId,
    missing: &BTreeSet<builder::Key>,
) -> std::result::Result<Vec<(builder::Key, Arc<ops::Image>)>, Failure> {
    if missing.is_empty() {
        return Ok(Vec::new());
    }
    // Compile and host-stage all missing modules first (pure CPU, coalesced across ranks by
    // `StageCache`), then load onto `device` one module at a time through `sanitizer_module_pacer`
    // so concurrent ranks never saturate the CUDA driver lock with bulk `cuModuleLoadData`.
    let _staged = compiler
        .prepare_load(device, missing)
        .map_err(|error| Failure::clean(format!("compiling candidate kernels: {error:#}")))?;

    let mut loaded = Vec::with_capacity(missing.len());
    for key in missing {
        let single = BTreeSet::from([key.clone()]);
        let prepared = compiler.prepare_load(device, &single).map_err(|error| {
            Failure::clean(format!("staging candidate kernel {key}: {error:#}"))
        })?;
        let images = if prepared.needs_load() {
            sanitizer_module_pacer().run(|| compiler.finish_load(prepared))
        } else {
            compiler.finish_load(prepared)
        }
        .map_err(|error| Failure::poisoned(format!("loading candidate kernel {key}: {error:#}")))?;
        loaded.extend(images);
    }
    Ok(loaded)
}

/// What a rank of the colocated sanitizer computes in beside its runner
/// ([`open_sanitizer_ranks`]): the activation memory its eager forwards allocate in, its arena
/// byte size, and the stream they run on.
///
/// Offline per-operator diagnostic regions are NOT pre-allocated here; they are allocated on
/// demand only after a `NumericGate` refusal (exact bytes, zero headroom or floor).
struct SanitizerRankMemory {
    /// The device memory the runner's activation region lies in, kept for as long as the runner
    /// addresses it.
    region: Arc<Storage>,
    /// Exact bytes of `region`.
    region_bytes: usize,
    /// The stream the runner computes on.
    stream: Stream,
}

/// One unit of a sanitizer rank's `PoisonPool` arena: the largest page alignment, so every class's
/// blocks align cleanly without excess padding.
const SANITIZER_UNIT: u64 = crate::storage::pool::layout::MAX_ALIGN;

/// Exact attention workspace bytes lent to the sanitizer's bounded replay batches (`32 MiB`,
/// replacing the serving engine's `512 MiB` workspace sized for 128 concurrent 131K-token
/// requests; `trtllm-gen` adapts dynamically to `workspace_bytes - counter`).
const SANITIZER_ATTENTION_WORKSPACE_BYTES: u64 = 32 << 20;

/// Exact [`crate::storage::pool::KvCacheConfig`] for a sanitizer rank with `units` arena units and
/// `slots` request slots: uses [`SANITIZER_ATTENTION_WORKSPACE_BYTES`] when the layout holds
/// appended KV classes and `queue_depth = 1` (sanitizer steps execute synchronously one at a time).
fn sanitizer_cache_config(
    model_runner: &ModelRunner,
    layout: Arc<CacheLayout>,
    (units, unit_bytes): (u32, u64),
    step: crate::storage::pool::StepCounts,
) -> crate::storage::pool::KvCacheConfig {
    let mut config = model_runner.cache_config(layout, (units, unit_bytes), None, step);
    if config.workspace_bytes > 0 {
        config.workspace_bytes = SANITIZER_ATTENTION_WORKSPACE_BYTES;
    }
    config.queue_depth = 1;
    // The sanitizer runs isolated replays in a local single-arena PoisonPool.
    config.write_protection = proto::config::WriteProtection::Off;
    config
}

/// Exact fixed GPU bytes (`StepPages` + `TableRing` + `per_page` + sanitizer attention workspace +
/// `Slots` buffers) required by [`open_sanitizer_ranks`] on `rank` for `selected_slots` request
/// slots, beyond the `PoisonPool` arena units and activation region. Zero estimation.
fn sanitizer_fixed_bytes(rank: &LoadedRank, selected_slots: u32) -> Result<u64> {
    let Loaded::Text(text) = &rank.loaded;
    let runner = rank.model_runner.with_slots(selected_slots);
    let layout = Arc::clone(service::lock(&text.cache).layout());
    let config = runner.step_config(text.model.as_ref())?;
    let step = step::ModelRunner::step_counts(&config, !layout.fields.is_empty());
    let cache_config = sanitizer_cache_config(&runner, layout, (1, SANITIZER_UNIT), step);
    let slots = step::ModelRunner::slot_bytes(&config, text.model.as_ref())?;
    Ok(cache_config.fixed_bytes().saturating_add(slots))
}

/// Exact VMM-rounded device activation region bytes required by [`open_sanitizer_ranks`] on `rank`
/// for `selected_slots` and `selected_buckets` (excluding unselected `ReplayBuffer` batches).
/// Zero estimation or headroom.
fn sanitizer_region_bytes(
    rank: &LoadedRank,
    selected_slots: u32,
    selected_buckets: &[Bucket],
) -> Result<u64> {
    let Loaded::Text(text) = &rank.loaded;
    let runner = rank.model_runner.with_slots(selected_slots);
    let config = runner.step_config(text.model.as_ref())?;
    let inputs = step::ModelRunner::input_bytes(&config, text.model.as_ref())?;
    let peak = text.profiles.region_bytes_for(inputs, selected_buckets);
    Ok((peak as usize)
        .max(1)
        .next_multiple_of(SANITIZER_VMM_GRANULARITY) as u64)
}

/// Exact VMM-rounded offline per-operator diagnostic comparison region bytes required by
/// [`sanitizer_comparison`] on `rank` for `selected_buckets` (zero floor, zero headroom).
fn sanitizer_diagnostic_bytes(rank: &LoadedRank, selected_buckets: &[Bucket]) -> u64 {
    let Loaded::Text(text) = &rank.loaded;
    let peak = text.profiles.diagnostic_bytes_for(selected_buckets);
    if peak == 0 {
        0
    } else {
        peak.next_multiple_of(SANITIZER_VMM_GRANULARITY as u64)
    }
}

/// Opens every rank loaded onto [`Backing::Sanitizer`], each on a thread of its own: a
/// `PoisonPool` arena of exact `arena_placed_bytes` (active + bystander poison blocks, zero
/// headroom), an activation region of exact profiled peak for `selected_buckets` rounded only to
/// hardware VMM granularity, and its runner over that arena with its rank's communicators, expert
/// union and content context.
fn open_sanitizer_ranks(
    ranks: &mut [LoadedRank],
    selected_slots: u32,
    arena_placed_bytes: u64,
    selected_buckets: &[Bucket],
    baselines: &[u64],
    memory_limit: u64,
) -> Result<Vec<SanitizerRankMemory>> {
    let source_scope = ops::current_scope();
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(ranks.len());
        for (index, rank) in ranks.iter_mut().enumerate() {
            let baseline = baselines.get(index).copied().unwrap_or(0);
            let source_scope = source_scope.clone();
            let handle = std::thread::Builder::new()
                .name(format!("sanitizer-open-{index}"))
                .spawn_scoped(scope, move || {
                    let _scope_guard = source_scope.as_ref().map(ops::SourceScope::enter);
                    open_sanitizer_rank(
                        rank,
                        selected_slots,
                        arena_placed_bytes,
                        selected_buckets,
                        baseline,
                        memory_limit,
                    )
                })
                .context("starting a sanitizer rank's opening")?;
            handles.push(handle);
        }
        handles
            .into_iter()
            .map(|handle| {
                handle
                    .join()
                    .map_err(|_| anyhow!("a sanitizer rank's opening panicked"))?
            })
            .collect::<Result<Vec<_>>>()
    })
}

/// One rank of [`open_sanitizer_ranks`].
fn open_sanitizer_rank(
    rank: &mut LoadedRank,
    selected_slots: u32,
    arena_placed_bytes: u64,
    selected_buckets: &[Bucket],
    baseline: u64,
    memory_limit: u64,
) -> Result<SanitizerRankMemory> {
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
    let stream = Stream::with_least_priority(device).with_context(|| {
        format!(
            "creating the sanitizer rank's least-priority stream on device {}",
            device.0
        )
    })?;

    // Exact `PoisonPool` arena + fixed KV structures (`StepPages` + `TableRing` + `per_page` +
    // sanitizer attention workspace), booked directly in Storage Server `DeviceStorage`
    // (`Item::Sanitizer`, enforced against `OutsideBound` + `DeviceBound`; zero headroom).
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
        workspace_bytes = cache_config.workspace_bytes,
        step_pages = step.pages,
        queue_depth = cache_config.queue_depth,
        "booking sanitizer PoisonPool arena and exact KV structures"
    );
    let mut booked = baseline.saturating_add(kv_total_bytes);
    reserve_outside(client, device, booked, memory_limit)?;
    let mut cache = KvStorage::open(
        cache_config,
        (device, &[], super::SANITIZER_ENGINE_ID),
        &crate::storage::exclusive::LocalStorage,
        &stream,
    )
    .context("opening the sanitizer rank's PoisonPool arena")?;
    cache.set_regions(CacheRegions {
        arena: 0,
        arena_ro: None,
        host: vec![None; layout.classes.len()],
    })?;
    let cache = Arc::new(Mutex::new(cache));
    if let Some(nvml) = measure_nvml(device, "open_poison_pool_arena")? {
        booked = booked.max(nvml);
        reserve_outside(client, device, booked, memory_limit)?;
    }
    text.units = units;
    text.unit = SANITIZER_UNIT;

    // Exact profiled activation peak for `selected_buckets` only, rounded to hardware VMM
    // granularity (zero headroom and no inflation from unselected ReplayBuffer batches).
    let inputs = step::ModelRunner::input_bytes(&config, text.model.as_ref())?;
    let graph_peak = text.profiles.region_bytes_for(inputs, selected_buckets);
    let region_bytes = (graph_peak as usize)
        .max(1)
        .next_multiple_of(SANITIZER_VMM_GRANULARITY);
    let slot_bytes = step::ModelRunner::slot_bytes(&config, text.model.as_ref())?;
    booked = booked.saturating_add((region_bytes as u64).saturating_add(slot_bytes));
    reserve_outside(client, device, booked, memory_limit)?;
    let region = Storage::linear(device, region_bytes)
        .context("allocating the sanitizer rank's activation region")?;
    let graphs = Graphs::new(
        stream.clone(),
        Arc::clone(kernels),
        region.lease(),
        inputs,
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
    let mut runner = model_runner.runner(
        Arc::clone(&text.model),
        config.clone(),
        graphs,
        Some(stream.clone()),
        &cache,
        text.group.clone(),
        member,
        kernels,
    )?;
    if text.has_content {
        runner.set_content()?;
    }
    runner.set_partitionings(model_runner.partitionings(&text.block_axes));
    Forward::graphs(&runner).adopt_profiles(&text.profiles);

    // Refresh exact measured process GPU memory after runner/stream/allocator setup.
    if let Some(nvml) = measure_nvml(device, "open_sanitizer_rank")? {
        booked = booked.max(nvml);
        reserve_outside(client, device, booked, memory_limit)?;
    }
    tracing::info!(
        device = device.0,
        arena_bytes,
        region_bytes,
        accounted_bytes = booked,
        memory_limit,
        "sanitizer rank opened with exact PoisonPool arena and activation region"
    );

    text.config = config;
    text.cache = cache;
    text.runner = Some(runner);
    Ok(SanitizerRankMemory {
        region,
        region_bytes,
        stream,
    })
}

/// Allocates an exact-sized offline diagnostic comparison region for post-rejection
/// `compare_operators` on `device` (zero floor, zero headroom), booked directly through Storage
/// Server `DeviceStorage` against `sanitizer_config.memory_limit`. Returns `Ok(None)` when
/// `graphs.shadow_peak(buckets) == 0`; otherwise returns `(storage, bytes, prior_outside_bytes)`
/// so the caller restores `prior_outside_bytes` after releasing the region.
fn sanitizer_comparison(
    device: DeviceId,
    client: Option<&StorageClient>,
    graphs: &Graphs,
    buckets: &[Bucket],
    memory_limit: u64,
) -> Result<Option<(Arc<Storage>, usize, u64)>> {
    let peak = usize::try_from(graphs.shadow_peak(buckets))
        .context("a sanitizer rank's diagnostic comparison region exceeds the address space")?;
    if peak == 0 {
        return Ok(None);
    }
    let bytes = peak.next_multiple_of(SANITIZER_VMM_GRANULARITY);
    let base = match client {
        Some(client) => client.sanitizer_usage(device)?,
        None => 0,
    };
    let next = base
        .checked_add(bytes as u64)
        .ok_or_else(|| anyhow!("sanitizer diagnostic reservation overflow on {device}"))?;
    reserve_outside(client, device, next, memory_limit)?;
    let region = Storage::linear(device, bytes).with_context(|| {
        let _ = reserve_outside(client, device, base, memory_limit);
        format!("allocating the sanitizer rank's offline diagnostic region of {bytes} bytes")
    })?;
    Ok(Some((region, bytes, base)))
}

/// Exact non-arena device bytes required by `loaded` for `selected_slots` and `selected_buckets`:
/// fixed KV structures (`StepPages`, tables, workspace, `Slots`), exact VMM-rounded activation
/// region, and exact VMM-rounded offline per-operator diagnostic scratch (`shadow_peak`).
/// Zero estimation or headroom.
fn sanitizer_non_arena_bytes(
    loaded: &[LoadedRank],
    selected_slots: u32,
    selected_buckets: &[Bucket],
) -> u64 {
    loaded
        .iter()
        .map(|rank| {
            let fixed = sanitizer_fixed_bytes(rank, selected_slots).unwrap_or(u64::MAX);
            let region =
                sanitizer_region_bytes(rank, selected_slots, selected_buckets).unwrap_or(u64::MAX);
            let diagnostic = sanitizer_diagnostic_bytes(rank, selected_buckets);
            fixed.saturating_add(region).saturating_add(diagnostic)
        })
        .max()
        .unwrap_or(0)
}

/// Exact extra non-arena GPU bytes observed via NVML during `open_sanitizer_ranks` + `golden_full`
/// (such as per-page structures, VMM alignment rounding, or runner/stream allocations freed on
/// reclaim) beyond `post_reclaim_nvml + fixed_plus_region_bytes`. Zero estimation.
pub(super) fn observed_open_overhead(
    measured_nvml: u64,
    prev_arena_bytes: u64,
    post_reclaim_nvml: u64,
    fixed_plus_region_bytes: u64,
) -> u64 {
    let observed_non_arena = measured_nvml.saturating_sub(prev_arena_bytes);
    let predicted_non_arena = post_reclaim_nvml.saturating_add(fixed_plus_region_bytes);
    observed_non_arena.saturating_sub(predicted_non_arena)
}

/// Offline post-rejection per-operator diagnostic on one rank. Allocates an exact-sized comparison
/// region through Storage Server `DeviceStorage` only for the duration of this diagnostic and
/// restores the outside-quota reservation immediately afterward.
fn compare_rank_offline(
    rank: &mut GoldenRank,
    candidate: &mut Candidate,
    plan: &ReplayPlan,
    (step, slots): (usize, &[u32]),
    memory_limit: u64,
) -> Result<ops::Compared> {
    let target_graphs = match candidate.replacement.as_ref() {
        Some((_, runner, _, _)) => Forward::graphs(runner),
        None => Forward::graphs(&rank.runner),
    };
    let target_bucket = &plan.buckets[plan.steps[step].bucket];
    let Some((comparison_storage, _, prior_outside)) = sanitizer_comparison(
        rank.device,
        rank.client.as_deref(),
        target_graphs,
        std::slice::from_ref(target_bucket),
        memory_limit,
    )?
    else {
        return Ok(ops::Compared {
            calls: 0,
            largest: 0.0,
            worst: None,
        });
    };

    let outcome = (|| -> Result<ops::Compared> {
        let comparison = Arc::new(Mutex::new(ops::Comparison::new(comparison_storage.lease())));
        rank.watch.phase("offline per-operator diagnostic");
        let active_runs: Vec<(u64, u64)> = rank
            .poison_layout
            .active_ranges
            .iter()
            .map(|r| (r.offset, r.bytes))
            .collect();
        service::lock(&rank.cache).poison_arena(&rank.stream, POISON_WORD, &active_runs)?;
        reset_region(&rank.region, &rank.stream)?;
        rank.runner
            .start_probe_slots(&plan.steps[0].columns, slots)?;
        for (index, earlier) in plan.steps[..step].iter().enumerate() {
            if !earlier.force_before.is_empty() {
                let updates: Vec<(u32, &[u32])> = earlier
                    .force_before
                    .iter()
                    .map(|(slot, futures)| (*slot, futures.as_slice()))
                    .collect();
                rank.runner.set_probe_futures_batch(&updates)?;
            }
            rank.watch.step(format!(
                "diagnostic prefix step {index} ({})",
                earlier.label
            ));
            let bucket = &plan.buckets[earlier.bucket];
            let graphs = Forward::graphs(&rank.runner);
            graphs.run_shadow_eager(
                &rank.runner,
                bucket,
                (Arc::clone(&rank.kernels), Arc::clone(&rank.watch) as _),
                |block| {
                    rank.runner
                        .probe_inputs(bucket, &earlier.columns, &rank.tables, block)
                },
                |_| rank.runner.shadow_forward(bucket).map(drop),
            )?;
        }

        let runner = match candidate.replacement.as_mut() {
            Some((model, runner, region, _)) => {
                if let Some((region, _)) = region {
                    reset_region(region, &rank.stream)?;
                }
                model.replaces(&rank.model);
                runner
            }
            None => &mut rank.runner,
        };
        let target = &plan.steps[step];
        if !target.force_before.is_empty() {
            let updates: Vec<(u32, &[u32])> = target
                .force_before
                .iter()
                .map(|(slot, futures)| (*slot, futures.as_slice()))
                .collect();
            runner.set_probe_futures_batch(&updates)?;
        }
        let bucket = &plan.buckets[target.bucket];
        rank.watch
            .step(format!("diagnostic step {step} ({})", target.label));
        let graphs = Forward::graphs(runner);
        Ok(graphs.run_shadow_diagnostic(
            runner,
            bucket,
            (Arc::clone(&rank.kernels), Arc::clone(&candidate.kernels)),
            rank.model.packages(),
            &candidate.changed,
            &comparison,
            |block| runner.probe_inputs(bucket, &target.columns, &rank.tables, block),
        )?)
    })();

    // Release temporary diagnostic comparison storage immediately and restore outside-quota bytes.
    drop(comparison_storage);
    let _ = platform::reclaim::flush();
    let _ = reserve_outside(
        rank.client.as_deref(),
        rank.device,
        prior_outside,
        memory_limit,
    );
    outcome
}

/// Maps a 1-based replay slot index in `plan` to its logical row in the full batch.
fn slot_full_row(plan: &ReplayPlan, slot: i32) -> Option<usize> {
    usize::try_from(slot)
        .ok()?
        .checked_sub(1)
        .and_then(|idx| plan.slot_to_full_row.get(idx).copied())
}

/// Projects `full`'s teacher-forcing outputs onto `half_plan`'s steps so `GoldenRef`'s `B/2 + B/2`
/// self-calibration follows the exact same token prefixes as `full`.
pub(super) fn project_forced_for_half(
    full_plan: &ReplayPlan,
    half_plan: &ReplayPlan,
    full_outputs: &SuiteOutputs,
) -> SuiteOutputs {
    // Map each `(scored_ordinal, full_row)` in `full` to its chosen token & futures.
    type ForcedRowInputs = (Vec<u32>, Vec<u32>);
    let mut prefill_chosen: BTreeMap<usize, u32> = BTreeMap::new();
    let mut prefill_futures: BTreeMap<usize, Vec<u32>> = BTreeMap::new();
    let mut decode_steps: Vec<BTreeMap<usize, ForcedRowInputs>> = Vec::new();

    for (step, out) in full_plan.steps.iter().zip(&full_outputs.steps) {
        if !step.scored {
            continue;
        }
        let is_decode = full_plan.buckets[step.bucket].is_decode();
        if is_decode {
            let mut per_row: BTreeMap<usize, (Vec<u32>, Vec<u32>)> = BTreeMap::new();
            for (idx, &full_row) in step.logical_rows.iter().enumerate() {
                if let Some(&tok) = out.chosen.get(idx) {
                    per_row.entry(full_row).or_default().0.push(tok);
                }
            }
            for (slot_pos, &slot) in step.columns.slots.iter().enumerate() {
                if let Some(full_row) = slot_full_row(full_plan, slot)
                    && let Some(fut) = out.futures.get(slot_pos)
                {
                    per_row.entry(full_row).or_default().1 = fut.clone();
                }
            }
            decode_steps.push(per_row);
        } else {
            for (idx, &full_row) in step.logical_rows.iter().enumerate() {
                if let Some(&tok) = out.chosen.get(idx) {
                    prefill_chosen.insert(full_row, tok);
                }
            }
            for (slot_pos, &slot) in step.columns.slots.iter().enumerate() {
                if let Some(full_row) = slot_full_row(full_plan, slot)
                    && let Some(fut) = out.futures.get(slot_pos)
                {
                    prefill_futures.insert(full_row, fut.clone());
                }
            }
        }
    }

    let mut steps = Vec::with_capacity(half_plan.steps.len());
    let mut decode_ordinal = 0_usize;
    for step in &half_plan.steps {
        if !step.scored {
            steps.push(StepOutputs::default());
            continue;
        }
        let is_decode = half_plan.buckets[step.bucket].is_decode();
        if is_decode {
            let mut chosen = Vec::with_capacity(step.logical_rows.len());
            let mut futures = Vec::with_capacity(step.columns.slots.len());
            if let Some(map) = decode_steps.get(decode_ordinal) {
                let mut cursors: BTreeMap<usize, usize> = BTreeMap::new();
                for &full_row in &step.logical_rows {
                    let cursor = cursors.entry(full_row).or_default();
                    let tok = map
                        .get(&full_row)
                        .and_then(|(toks, _)| toks.get(*cursor).copied())
                        .unwrap_or(0);
                    *cursor += 1;
                    chosen.push(tok);
                }
                for &slot in &step.columns.slots {
                    let full_row = slot_full_row(half_plan, slot).unwrap_or(0);
                    let fut = map
                        .get(&full_row)
                        .map(|(_, f)| f.clone())
                        .unwrap_or_default();
                    futures.push(fut);
                }
            }
            decode_ordinal += 1;
            steps.push(StepOutputs {
                rows: chosen.len(),
                chosen,
                logits: Vec::new(),
                futures,
                lengths: Vec::new(),
                scored: true,
            });
        } else {
            let chosen: Vec<u32> = step
                .logical_rows
                .iter()
                .map(|r| prefill_chosen.get(r).copied().unwrap_or(0))
                .collect();
            let futures: Vec<Vec<u32>> = step
                .columns
                .slots
                .iter()
                .map(|&slot| {
                    let full_row = slot_full_row(half_plan, slot).unwrap_or(0);
                    prefill_futures.get(&full_row).cloned().unwrap_or_default()
                })
                .collect();
            steps.push(StepOutputs {
                rows: chosen.len(),
                chosen,
                logits: Vec::new(),
                futures,
                lengths: Vec::new(),
                scored: true,
            });
        }
    }
    SuiteOutputs { steps }
}

/// Per-row predecessor output slice extracted from one scored step for [`project_published_row_prefix`]:
/// `(per_position_(chosen, logits), futures, optional_accepted_length)`.
type RowStepProjection<'a> = (Vec<(u32, &'a [f32])>, Vec<u32>, Option<u32>);

/// Projects a predecessor epoch's published `GoldenRef` [`SuiteOutputs`] onto `target_plan` when
/// `target_plan` was built from a strict verbatim row-prefix subset `0..k` of `pred_batch`
/// (preserving every token, seed, and `D = 4` follow-up of those `k` rows verbatim).
///
/// Returns `None` if `pred_batch`'s rebuilt plan does not structurally match `pred_outputs` step
/// for step or if any scored row/step required by `target_plan` is missing from `pred_outputs`, so
/// callers cleanly fall back to `Uncompared` rather than comparing misaligned rows.
pub(super) fn project_published_row_prefix(
    pred_batch: &ReplayBatch,
    pred_outputs: &SuiteOutputs,
    target_plan: &ReplayPlan,
    shape: &ReplayShape,
    page: u32,
) -> Option<SuiteOutputs> {
    let indices: Vec<usize> = (0..pred_batch.rows.len()).collect();
    let pred_plan =
        ReplayPlan::build_subset(&pred_batch.rows, &indices, shape, page, false).ok()?;
    if pred_plan.steps.len() != pred_outputs.steps.len() {
        return None;
    }

    let mut vocab: Option<usize> = None;
    let mut prefill_rows: BTreeMap<usize, RowStepProjection<'_>> = BTreeMap::new();
    let mut decode_steps: Vec<BTreeMap<usize, RowStepProjection<'_>>> = Vec::new();

    for (step, out) in pred_plan.steps.iter().zip(&pred_outputs.steps) {
        if step.scored != out.scored {
            return None;
        }
        if !step.scored {
            continue;
        }
        if out.rows == 0
            || out.rows != step.logical_rows.len()
            || out.chosen.len() != out.rows
            || !out.logits.len().is_multiple_of(out.rows)
        {
            return None;
        }
        let step_vocab = out.logits.len() / out.rows;
        if let Some(expected) = vocab {
            if step_vocab != expected {
                return None;
            }
        } else {
            vocab = Some(step_vocab);
        }

        let is_decode = pred_plan.buckets[step.bucket].is_decode();
        let mut per_row: BTreeMap<usize, RowStepProjection<'_>> = BTreeMap::new();
        for (idx, &full_row) in step.logical_rows.iter().enumerate() {
            let tok = out.chosen[idx];
            let slice = &out.logits[idx * step_vocab..(idx + 1) * step_vocab];
            per_row.entry(full_row).or_default().0.push((tok, slice));
        }
        for (slot_pos, &slot) in step.columns.slots.iter().enumerate() {
            let full_row = slot_full_row(&pred_plan, slot)?;
            let entry = per_row.entry(full_row).or_default();
            if let Some(fut) = out.futures.get(slot_pos) {
                entry.1 = fut.clone();
            }
            if let Some(&len) = out.lengths.get(slot_pos) {
                entry.2 = Some(len);
            }
        }

        if is_decode {
            decode_steps.push(per_row);
        } else {
            for (full_row, proj) in per_row {
                prefill_rows.insert(full_row, proj);
            }
        }
    }

    let vocab = vocab?;
    let mut steps = Vec::with_capacity(target_plan.steps.len());
    let mut decode_ordinal = 0_usize;
    let mut scored_count = 0_usize;

    for step in &target_plan.steps {
        if !step.scored {
            steps.push(StepOutputs::default());
            continue;
        }
        scored_count += 1;
        let is_decode = target_plan.buckets[step.bucket].is_decode();
        let source = if is_decode {
            let map = decode_steps.get(decode_ordinal)?;
            decode_ordinal += 1;
            map
        } else {
            &prefill_rows
        };

        let mut chosen = Vec::with_capacity(step.logical_rows.len());
        let mut logits = Vec::with_capacity(step.logical_rows.len().checked_mul(vocab)?);
        let mut cursors: BTreeMap<usize, usize> = BTreeMap::new();
        for &full_row in &step.logical_rows {
            let (positions, _, _) = source.get(&full_row)?;
            let cursor = cursors.entry(full_row).or_default();
            let &(tok, slice) = positions.get(*cursor)?;
            *cursor += 1;
            chosen.push(tok);
            logits.extend_from_slice(slice);
        }

        let mut futures = Vec::with_capacity(step.columns.slots.len());
        let mut lengths = Vec::with_capacity(step.columns.slots.len());
        let mut any_futures = false;
        let mut any_lengths = false;
        for &slot in &step.columns.slots {
            let full_row = slot_full_row(target_plan, slot)?;
            let (_, fut, len) = source.get(&full_row)?;
            if !fut.is_empty() {
                any_futures = true;
            }
            futures.push(fut.clone());
            if let Some(len) = len {
                any_lengths = true;
                lengths.push(*len);
            }
        }
        if !any_futures {
            futures.clear();
        }
        if !any_lengths {
            lengths.clear();
        } else if lengths.len() != step.columns.slots.len() {
            return None;
        }

        steps.push(StepOutputs {
            rows: chosen.len(),
            chosen,
            logits,
            futures,
            lengths,
            scored: true,
        });
    }

    if scored_count == 0 || decode_ordinal != decode_steps.len() {
        return None;
    }
    Some(SuiteOutputs { steps })
}

/// Settles driver-attributed NVML bytes for `device` into `StorageTag::Sanitizer` when an
/// accounting backend is registered on this device.
fn settle_sanitizer_device(device: DeviceId) {
    if !platform::private::is_registered(device) {
        return;
    }
    let result = platform::private::MeasuredWindow::enter(
        device,
        platform::private::StorageTag::Sanitizer,
        0,
    )
    .and_then(|window| window.settle_current());
    if let Err(error) = result {
        tracing::debug!(
            device = %device,
            %error,
            "settling sanitizer process NVML bytes after replay forward failed"
        );
    }
}

/// Settles per-GPU driver-attributed NVML bytes into `Item::Sanitizer` in parallel across devices
/// so per-GPU measurement windows do not serialize across ranks.
fn settle_sanitizer_devices(devices: &[DeviceId]) {
    if devices.len() <= 1 {
        for &device in devices {
            settle_sanitizer_device(device);
        }
        return;
    }
    std::thread::scope(|scope| {
        for &device in devices {
            let _ = std::thread::Builder::new()
                .name(format!("sanitizer-settle-{}", device.0))
                .spawn_scoped(scope, move || settle_sanitizer_device(device));
        }
    });
}

type RankSuiteResult = (Option<SuiteOutputs>, Option<PoisonTampering>);

fn run_replay_suites(
    ranks: &mut [GoldenRank],
    candidates: Option<&mut [Candidate]>,
    plan: &ReplayPlan,
    forced: Option<&SuiteOutputs>,
    phase: &'static str,
    pause: Duration,
    verify_poison: bool,
) -> Result<Vec<RankSuiteResult>> {
    let forced_per_rank: Vec<Option<SuiteOutputs>> = ranks
        .iter()
        .map(|rank| {
            if candidates.is_some() {
                rank.golden_outputs.clone()
            } else {
                forced.filter(|_| rank.golden_outputs.is_some()).cloned()
            }
        })
        .collect();
    run_replay_suites_with_forced(
        ranks,
        candidates,
        plan,
        &forced_per_rank,
        phase,
        pause,
        verify_poison,
    )
}

#[allow(clippy::too_many_arguments)]
fn run_replay_suites_with_forced(
    ranks: &mut [GoldenRank],
    candidates: Option<&mut [Candidate]>,
    plan: &ReplayPlan,
    forced_per_rank: &[Option<SuiteOutputs>],
    phase: &'static str,
    pause: Duration,
    verify_poison: bool,
) -> Result<Vec<RankSuiteResult>> {
    let barrier = (ranks.len() > 1).then(|| RankBarrier::new(ranks.len()));
    let multi_host = ranks
        .iter()
        .any(|rank| rank.model_runner.world_size() > ranks.len());
    std::thread::scope(|scope| {
        let handles: Vec<_> = match candidates {
            Some(candidates) => ranks
                .iter_mut()
                .zip(candidates.iter_mut())
                .zip(forced_per_rank.iter())
                .enumerate()
                .map(|(index, ((rank, candidate), forced))| {
                    let kernels = Arc::clone(&candidate.kernels);
                    let barrier = barrier.clone();
                    spawn_rank(scope, index, move || {
                        let (runner, region) = match candidate.replacement.as_mut() {
                            Some((_, runner, region, _)) => (
                                runner,
                                region.as_ref().map_or(&rank.region, |(region, _)| region),
                            ),
                            None => (&mut rank.runner, &rank.region),
                        };
                        reported(
                            index,
                            run_replay_suite(
                                runner,
                                (
                                    &rank.cache,
                                    &rank.poison_layout,
                                    region,
                                    &rank.tables,
                                    &rank.stream,
                                    &mut rank.readback,
                                ),
                                (kernels, &rank.watch, barrier),
                                plan,
                                forced.as_ref(),
                                (index, phase, pause, verify_poison, multi_host),
                            ),
                        )
                    })
                })
                .collect(),
            None => ranks
                .iter_mut()
                .zip(forced_per_rank.iter())
                .enumerate()
                .map(|(index, (rank, forced))| {
                    let kernels = Arc::clone(&rank.kernels);
                    let barrier = barrier.clone();
                    spawn_rank(scope, index, move || {
                        reported(
                            index,
                            run_replay_suite(
                                &mut rank.runner,
                                (
                                    &rank.cache,
                                    &rank.poison_layout,
                                    &rank.region,
                                    &rank.tables,
                                    &rank.stream,
                                    &mut rank.readback,
                                ),
                                (kernels, &rank.watch, barrier),
                                plan,
                                forced.as_ref(),
                                (index, phase, pause, verify_poison, multi_host),
                            ),
                        )
                    })
                })
                .collect(),
        };
        handles
            .into_iter()
            .enumerate()
            .map(|(index, spawned)| {
                let handle = spawned
                    .with_context(|| format!("starting sanitizer rank {index}'s replay thread"))?;
                handle
                    .join()
                    .map_err(|_| anyhow!("a sanitizer rank's replay panicked"))?
            })
            .collect()
    })
}

fn reported<T>(rank: usize, result: Result<T>) -> Result<T> {
    if let Err(error) = &result {
        tracing::error!(rank, error = %format!("{error:#}"), "a sanitizer rank's replay failed");
    }
    result
}

fn reset_region(region: &Arc<Storage>, stream: &Stream) -> Result<()> {
    platform::fill_u8(&region.lease(), 0, stream)
        .context("clearing the sanitizer rank's activation region")?
        .wait()
        .context("waiting for the sanitizer rank's activation region clear")?;
    Ok(())
}

#[allow(clippy::type_complexity)]
fn run_replay_suite(
    runner: &mut step::ModelRunner,
    (cache, poison_layout, region, tables, stream, readback): (
        &Mutex<KvStorage>,
        &PoisonLayout,
        &Arc<Storage>,
        &PageTable,
        &Stream,
        &mut PinnedReadback,
    ),
    (kernels, watch, barrier): (Arc<ops::Generation>, &Arc<Watch>, Option<Arc<RankBarrier>>),
    plan: &ReplayPlan,
    forced: Option<&SuiteOutputs>,
    (rank_index, phase, pause, verify_poison, multi_host): (
        usize,
        &'static str,
        Duration,
        bool,
        bool,
    ),
) -> Result<RankSuiteResult> {
    let intra_pace = effective_intra_step_pace_for(pause, multi_host);
    let mut pace_guard = watch.pace_guard(Some(intra_pace), barrier);
    let mut side = RankSide {
        runner,
        cache,
        poison_layout,
        region,
        tables,
        stream,
        readback,
        kernels,
        watch,
        rank_index,
        phase,
        pause: effective_inter_step_pause(pause),
        intra_pace,
    };
    let outputs = run_replay_steps(&mut side, plan, forced)?;
    pace_guard.finish();
    let tampering = if verify_poison {
        side.verify_poison()?
    } else {
        None
    };
    Ok((outputs, tampering))
}

/// Device-or-host replay execution side used by [`run_replay_steps`] and unit/behavioral tests.
pub(crate) trait ReplaySide {
    /// Poisons `PoisonPool` with `0x7FC0_0000`, resets active slots, and prepares `plan`.
    fn start(&mut self, plan: &ReplayPlan) -> Result<()>;

    /// Executes step `index` of `plan` and returns its host outputs (`None` on non-logit ranks).
    fn step(&mut self, plan: &ReplayPlan, index: usize) -> Result<Option<StepOutputs>>;

    /// Forces `slot`'s next inputs (`[token, draft_1, ...]`) on the device before the next step.
    fn force(&mut self, slot: u32, futures: &[u32]) -> Result<()>;

    /// Batched counterpart of [`Self::force`]: defaults to sequential `force` calls and is
    /// overridden by GPU ranks to sync once across all forced slots of a step.
    fn force_batch(&mut self, updates: &[(u32, &[u32])]) -> Result<()> {
        for &(slot, futures) in updates {
            self.force(slot, futures)?;
        }
        Ok(())
    }

    /// Verifies byte-for-byte that every bystander/guard range of `PoisonPool` still holds
    /// `0x7FC0_0000`. Returns `Ok(None)` iff zero bystander bytes were modified.
    fn verify_poison(&mut self) -> Result<Option<PoisonTampering>>;
}

impl<T: ReplaySide + ?Sized> ReplaySide for &mut T {
    fn start(&mut self, plan: &ReplayPlan) -> Result<()> {
        (**self).start(plan)
    }

    fn step(&mut self, plan: &ReplayPlan, index: usize) -> Result<Option<StepOutputs>> {
        (**self).step(plan, index)
    }

    fn force(&mut self, slot: u32, futures: &[u32]) -> Result<()> {
        (**self).force(slot, futures)
    }

    fn force_batch(&mut self, updates: &[(u32, &[u32])]) -> Result<()> {
        (**self).force_batch(updates)
    }

    fn verify_poison(&mut self) -> Result<Option<PoisonTampering>> {
        (**self).verify_poison()
    }
}

struct RankSide<'a> {
    runner: &'a mut step::ModelRunner,
    cache: &'a Mutex<KvStorage>,
    poison_layout: &'a PoisonLayout,
    region: &'a Arc<Storage>,
    tables: &'a PageTable,
    stream: &'a Stream,
    readback: &'a mut PinnedReadback,
    kernels: Arc<ops::Generation>,
    watch: &'a Arc<Watch>,
    rank_index: usize,
    phase: &'static str,
    pause: Duration,
    intra_pace: IntraStepPace,
}

/// Metadata for a single replay step's async DMA copies queued into a rank's reusable
/// [`PinnedBuffer`] before [`crate::runner::graphs::Graphs::run_shadow_eager`]'s single stream
/// synchronization.
struct StagedReadback {
    pinned: Arc<PinnedBuffer>,
    issued: platform::Event<platform::Recording>,
    chosen_len: usize,
    logits: Option<(usize, usize, DType)>,
    state: Option<(usize, usize, usize, usize, usize)>,
}

impl ReplaySide for RankSide<'_> {
    fn start(&mut self, plan: &ReplayPlan) -> Result<()> {
        self.watch.phase(self.phase);
        let active_runs: Vec<(u64, u64)> = self
            .poison_layout
            .active_ranges
            .iter()
            .map(|r| (r.offset, r.bytes))
            .collect();
        let prep_began = Instant::now();
        service::lock(self.cache).poison_arena(self.stream, POISON_WORD, &active_runs)?;
        reset_region(self.region, self.stream)?;
        self.runner
            .start_probe_slots(&plan.steps[0].columns, &plan.active_slots)?;
        let prep_yield = self.intra_pace.yield_for(prep_began.elapsed());
        if !prep_yield.is_zero() {
            std::thread::sleep(prep_yield);
        }
        Ok(())
    }

    fn step(&mut self, plan: &ReplayPlan, index: usize) -> Result<Option<StepOutputs>> {
        let step = &plan.steps[index];
        let total = plan.steps.len();
        self.watch
            .step(format!("step {}/{total} ({})", index + 1, step.label));
        // Align all local ranks immediately before entering the GPU step so every rank enters
        // layer 0's first NVLS collective on the same microsecond (eliminating open_candidate skew).
        self.watch.align_before_step();
        let began = Instant::now();
        let bucket = &plan.buckets[step.bucket];
        let rows = bucket.logits() as usize;
        let scored = step.scored;
        let speculates = plan.speculates();
        let runner = &*self.runner;
        let tables = self.tables;
        let readback = &mut *self.readback;
        let staged = Forward::graphs(runner).run_shadow_eager(
            runner,
            bucket,
            (Arc::clone(&self.kernels), Arc::clone(self.watch) as _),
            |block| runner.probe_inputs(bucket, &step.columns, tables, block),
            |stream| {
                let Some((chosen, logits)) = runner.shadow_forward(bucket)? else {
                    return Ok(None);
                };
                let staged = queue_probe_readback(
                    runner,
                    stream,
                    readback,
                    (&chosen, &logits),
                    scored,
                    speculates,
                )?;
                Ok(Some(staged))
            },
        )?;
        let Some(staged) = staged else {
            return Ok(None);
        };
        let outputs = decode_probe_readback(runner, staged, rows, scored, &step.columns.slots)?;
        if self.rank_index == 0 {
            tracing::info!(
                phase = self.phase,
                step = index + 1,
                total_steps = total,
                label = step.label,
                scored = step.scored,
                elapsed_ms = began.elapsed().as_millis() as u64,
                "sanitizer replay step completed"
            );
        }
        // Closed-loop inter-step pacing yield: respects both the baseline inter-step pause and
        // the `<= 20%` duty-cycle yield for the step's trailing chunk since the last intra-step
        // drain.
        let tail_yield = self.intra_pace.yield_for(self.watch.active_tail_elapsed());
        let step_pause = self.pause.max(tail_yield);
        if !step_pause.is_zero() {
            std::thread::sleep(step_pause);
        }
        Ok(Some(outputs))
    }

    fn force(&mut self, slot: u32, futures: &[u32]) -> Result<()> {
        Ok(self.runner.set_probe_futures(slot, futures)?)
    }

    fn force_batch(&mut self, updates: &[(u32, &[u32])]) -> Result<()> {
        Ok(self.runner.set_probe_futures_batch(updates)?)
    }

    fn verify_poison(&mut self) -> Result<Option<PoisonTampering>> {
        self.watch.phase("verifying PoisonPool bystander integrity");
        let cache = service::lock(self.cache);
        let held = cache.arena_held_bytes();
        let verified = self.poison_layout.verified_ranges(held);
        let raw_ranges: Vec<(u64, u64)> = verified
            .iter()
            .map(|(_, range)| (range.offset, range.bytes))
            .collect();
        let buffers = cache.read_arena_ranges(&raw_ranges, self.stream)?;
        drop(cache);

        let mut total_tampered = 0_usize;
        let mut first: Option<PoisonTampering> = None;
        for ((label, range), host_bytes) in verified.iter().zip(&buffers) {
            if let Some(found) = verify_poison_slice(range.offset, host_bytes, label) {
                total_tampered += found.tampered_bytes;
                if first.is_none() {
                    first = Some(found);
                }
            }
        }
        if let Some(mut first) = first {
            first.tampered_bytes = total_tampered;
            return Ok(Some(first));
        }
        Ok(None)
    }
}

/// Runs every step of `plan` on `side`, injecting explicit `force_before` inputs (captured real
/// tokens / observed follow-ups) and teacher-forcing onto `reference` outputs when provided.
pub(crate) fn run_replay_steps(
    side: &mut impl ReplaySide,
    plan: &ReplayPlan,
    reference: Option<&SuiteOutputs>,
) -> Result<Option<SuiteOutputs>> {
    side.start(plan)?;

    let mut steps = Vec::with_capacity(plan.steps.len());
    for index in 0..plan.steps.len() {
        let step = &plan.steps[index];
        if !step.force_before.is_empty() {
            let updates: Vec<(u32, &[u32])> = step
                .force_before
                .iter()
                .map(|(slot, futures)| (*slot, futures.as_slice()))
                .collect();
            side.force_batch(&updates)?;
        }
        let Some(outputs) = side
            .step(plan, index)
            .with_context(|| format!("replay step {index} ({})", step.label))?
        else {
            return Ok(None);
        };

        // Teacher-force subsequent steps onto `reference`'s next inputs whenever present.
        if let Some(kept) = reference.and_then(|ref_suite| ref_suite.steps.get(index))
            && step.scored
        {
            let bucket = &plan.buckets[step.bucket];
            if plan.speculates() && !kept.futures.is_empty() {
                let mut updates = Vec::new();
                let futures = step.columns.slots.iter().zip(&outputs.futures);
                for ((&slot, next), kept) in futures.zip(&kept.futures) {
                    let width = next.len().min(kept.len());
                    if width > 0 && next[..width] != kept[..width] {
                        let slot = u32::try_from(slot).context("a replay slot past u32")?;
                        updates.push((slot, &kept[..width]));
                    }
                }
                if !updates.is_empty() {
                    side.force_batch(&updates)?;
                }
            } else {
                let forced_tokens: Vec<(u32, [u32; 1])> =
                    last_choices((step, bucket), &outputs, kept)
                        .into_iter()
                        .filter(|&(_, chose, kept_tok)| chose != kept_tok)
                        .map(|(slot, _, kept_tok)| (slot, [kept_tok]))
                        .collect();
                if !forced_tokens.is_empty() {
                    let updates: Vec<(u32, &[u32])> = forced_tokens
                        .iter()
                        .map(|(slot, tok)| (*slot, tok.as_slice()))
                        .collect();
                    side.force_batch(&updates)?;
                }
            }
        }
        steps.push(outputs);
    }
    Ok((!steps.is_empty()).then_some(SuiteOutputs { steps }))
}

/// Whether `own`, a rank's already-computed free-running `golden_full` suite, differed from
/// `predecessor` at any feeding scored step in a way that [`run_replay_steps`] would teacher-force
/// into a subsequent step. Returns `false` when every next input read by later steps already
/// matches `predecessor`, so [`Session::succeed`] can compare `own` directly without a redundant
/// second GPU pass.
pub(super) fn needs_forced_rerun(
    plan: &ReplayPlan,
    predecessor: &SuiteOutputs,
    own: &SuiteOutputs,
) -> bool {
    if predecessor.steps.len() != own.steps.len() || predecessor.steps.len() != plan.steps.len() {
        return true;
    }
    let Some(last_scored) = plan.steps.iter().rposition(|step| step.scored) else {
        return false;
    };
    for index in 0..last_scored {
        let step = &plan.steps[index];
        if !step.scored {
            continue;
        }
        let kept = &predecessor.steps[index];
        let next = &own.steps[index];
        let bucket = &plan.buckets[step.bucket];
        if plan.speculates() && !kept.futures.is_empty() {
            if next.futures.len() != kept.futures.len() || next.lengths != kept.lengths {
                return true;
            }
            for (next_row, kept_row) in next.futures.iter().zip(&kept.futures) {
                let width = next_row.len().min(kept_row.len());
                if width > 0 && next_row[..width] != kept_row[..width] {
                    return true;
                }
            }
        } else {
            for (_, chose, kept_tok) in last_choices((step, bucket), next, kept) {
                if chose != kept_tok {
                    return true;
                }
            }
        }
    }
    false
}

/// High-level pure-pipeline helper used by behavioral tests to exercise the exact sanitizer flow
/// (pinned Gen 0 `GoldenRef` full -> Candidate full + `PoisonPool` bystander verification ->
/// mathematically equivalent lazy `B/2 + B/2` self-calibration only on non-zero divergence or hard
/// gate failure -> [`evaluate_gate`]) over any [`ReplaySide`] pair.
#[cfg(test)]
pub(crate) fn run_calibrated_verification<G: ReplaySide, C: ReplaySide>(
    golden: &mut G,
    candidate: &mut C,
    plan: &CalibratedPlan,
    tolerance: f64,
) -> Result<(GateMetrics, Verdict)> {
    let (metrics, verdict, _) =
        run_lazy_calibrated_verification(golden, candidate, plan, tolerance)?;
    Ok((metrics, verdict))
}

/// Merges peer [`CalibrationBaseline`] observations across hosts by taking the conservative
/// element-wise maximum of `eps_nat_max`, `eps_nat_mean`, and `rows`, and summing non-finite rows.
pub(crate) fn merge_calibration_baselines(
    parts: impl IntoIterator<Item = CalibrationBaseline>,
) -> CalibrationBaseline {
    let mut cal = CalibrationBaseline::default();
    for part in parts {
        cal.eps_nat_max = cal.eps_nat_max.max(part.eps_nat_max);
        cal.eps_nat_mean = cal.eps_nat_mean.max(part.eps_nat_mean);
        cal.rows = cal.rows.max(part.rows);
        cal.non_finite_rows += part.non_finite_rows;
    }
    cal
}

/// Pure-CPU calibration helper mirroring [`Session::ensure_calibrated_for_publish`]: reuses any
/// already-populated (`rows > 0`) in-session or published baseline without re-running `B/2`, and
/// otherwise executes matched-sample `B/2` self-calibration on `golden` so no published `HSB1`
/// reference ever carries `rows == 0` (`eps_nat = 0.0`).
#[cfg(test)]
pub(crate) fn resolve_publish_calibration<G: ReplaySide>(
    golden: &mut G,
    golden_full: Option<&SuiteOutputs>,
    plan: &CalibratedPlan,
    in_session: CalibrationBaseline,
    published_existing: Option<CalibrationBaseline>,
) -> Result<(CalibrationBaseline, bool)> {
    let existing =
        merge_calibration_baselines(std::iter::once(in_session).chain(published_existing));
    if existing.rows > 0 {
        return Ok((existing, false));
    }
    let mut half_outputs = Vec::with_capacity(plan.halves.len());
    for half_plan in &plan.halves {
        let forced = golden_full.map(|full| project_forced_for_half(&plan.full, half_plan, full));
        half_outputs.push(run_replay_steps(golden, half_plan, forced.as_ref())?);
    }
    let assembled = plan.reassemble_halves(&half_outputs);
    let cal_tally = GateTally::of(&plan.full, &[golden_full], &[assembled]);
    Ok((cal_tally.into_calibration(), true))
}

/// Companion to [`run_calibrated_verification`] returning `(metrics, verdict, calibration_ran)` so
/// tests can verify both the exact-zero skip path and the non-zero `B/2` self-calibration trigger.
#[cfg(test)]
pub(crate) fn run_lazy_calibrated_verification<G: ReplaySide, C: ReplaySide>(
    golden: &mut G,
    candidate: &mut C,
    plan: &CalibratedPlan,
    tolerance: f64,
) -> Result<(GateMetrics, Verdict, bool)> {
    let golden_full = run_replay_steps(golden, &plan.full, None)?;
    let cand_full = run_replay_steps(candidate, &plan.full, golden_full.as_ref())?;
    let tampering = candidate.verify_poison()?;
    let mut cand_tally = GateTally::of(&plan.full, &[golden_full.as_ref()], &[cand_full]);
    cand_tally.record_poison(tampering);

    let (calibration, calibration_ran) = if cand_tally.is_exact_zero_match(false) {
        (CalibrationBaseline::default(), false)
    } else {
        let mut half_outputs = Vec::with_capacity(plan.halves.len());
        for half_plan in &plan.halves {
            let forced = golden_full
                .as_ref()
                .map(|full| project_forced_for_half(&plan.full, half_plan, full));
            half_outputs.push(run_replay_steps(golden, half_plan, forced.as_ref())?);
        }
        let assembled = plan.reassemble_halves(&half_outputs);
        let cal_tally = GateTally::of(&plan.full, &[golden_full.as_ref()], &[assembled]);
        (cal_tally.into_calibration(), true)
    };
    let metrics = cand_tally.into_metrics(calibration, tolerance);
    let verdict = evaluate_gate(&metrics, tolerance);
    Ok((metrics, verdict, calibration_ran))
}

fn last_choices(
    (step, bucket): (&ReplayStep, &Bucket),
    outputs: &StepOutputs,
    kept: &StepOutputs,
) -> Vec<(u32, u32, u32)> {
    let rows = &step.columns.rows;
    rows.calls
        .iter()
        .filter_map(|call| {
            let last_row = call.rows.end.checked_sub(1)? as usize;
            let logits_row = match bucket.is_decode() {
                true => usize::try_from(*rows.query_offsets.get(last_row + 1)? - 1).ok()?,
                false => last_row,
            };
            Some((
                call.slot,
                *outputs.chosen.get(logits_row)?,
                *kept.chosen.get(logits_row)?,
            ))
        })
        .collect()
}

/// Queues async DtoH copies of `chosen`, `logits` (when `scored`), and (when `speculates`) the
/// whole `future` and `lengths` tables into `readback`'s reusable page-locked host buffer on
/// `stream`, behind the step's forward and ahead of
/// [`crate::runner::graphs::Graphs::run_shadow_eager`]'s single synchronization.
fn queue_probe_readback(
    runner: &step::ModelRunner,
    stream: &Stream,
    readback: &mut PinnedReadback,
    (chosen, logits): (&Tensor, &Tensor),
    scored: bool,
    speculates: bool,
) -> crate::error::Result<StagedReadback> {
    let tensor_lease = |tensor: &Tensor| -> crate::error::Result<(platform::Lease, usize)> {
        if !tensor.is_contiguous() {
            return Err(crate::error::Error::Invariant(
                "a sanitizer step's outputs are not contiguous".into(),
            ));
        }
        let bytes = tensor
            .dtype()
            .storage_bytes(tensor.elem_count())
            .ok_or_else(|| {
                crate::error::Error::Invariant("a sanitizer output's size overflows".into())
            })?;
        let lease = crate::runner::span(tensor, bytes as u64)?;
        Ok((lease, bytes))
    };

    let (chosen_src, chosen_len) = tensor_lease(chosen)?;
    let mut total = chosen_len;

    let logits_lease = if scored {
        let (src, len) = tensor_lease(logits)?;
        let offset = total.next_multiple_of(16);
        total = offset + len;
        Some((src, (offset, len, logits.dtype())))
    } else {
        None
    };

    let state_leases = if speculates {
        let (future_src, future_stride, future_width, lengths_src) = runner.probe_state_leases()?;
        let future_offset = total.next_multiple_of(16);
        let future_len = future_src.bytes() as usize;
        let lengths_offset = (future_offset + future_len).next_multiple_of(16);
        let lengths_len = lengths_src.bytes() as usize;
        total = lengths_offset + lengths_len;
        Some((
            future_src,
            lengths_src,
            (
                future_offset,
                future_stride,
                future_width,
                lengths_offset,
                lengths_len,
            ),
        ))
    } else {
        None
    };

    let pinned = readback.ensure(total)?;
    let dst = pinned.lease();
    let mut batch = platform::CopyBatch::new();
    batch.push(dst.slice(0, chosen_len as u64)?, chosen_src)?;
    let logits_meta = if let Some((logits_src, meta)) = logits_lease {
        let (offset, len, _) = meta;
        batch.push(dst.slice(offset as u64, len as u64)?, logits_src)?;
        Some(meta)
    } else {
        None
    };
    let state = if let Some((future_src, lengths_src, meta)) = state_leases {
        let (future_offset, _, _, lengths_offset, lengths_len) = meta;
        batch.push(
            dst.slice(future_offset as u64, future_src.bytes())?,
            future_src,
        )?;
        batch.push(
            dst.slice(lengths_offset as u64, lengths_len as u64)?,
            lengths_src,
        )?;
        Some(meta)
    } else {
        None
    };
    let issued = batch.submit(stream)?;
    Ok(StagedReadback {
        pinned,
        issued,
        chosen_len,
        logits: logits_meta,
        state,
    })
}

/// Decodes a synchronized [`StagedReadback`] from its page-locked host buffer into
/// [`StepOutputs`], converting large BF16/F16 logits buffers in parallel across bounded threads.
fn decode_probe_readback(
    runner: &step::ModelRunner,
    staged: StagedReadback,
    rows: usize,
    scored: bool,
    step_slots: &[i32],
) -> Result<StepOutputs> {
    // `run_shadow_eager` already synchronized the stream, so releasing `issued` completes at once
    // and returns every copy lease before reading the pinned buffer.
    staged.issued.wait()?;
    // SAFETY: the stream synchronized before `staged.issued.wait()` returned, so no device DMA
    // writes `staged.pinned` while we read it.
    let raw = unsafe { staged.pinned.as_slice() };
    let chosen_bytes = &raw[..staged.chosen_len];

    let chosen: Vec<u32> = chosen_bytes
        .as_chunks::<4>()
        .0
        .iter()
        .take(rows)
        .map(|word| u32::from_ne_bytes(*word))
        .collect();
    let logits = match staged.logits {
        None => Vec::new(),
        Some((offset, len, dtype)) => {
            let logits_bytes = &raw[offset..offset + len];
            match dtype {
                DType::F32 => {
                    let count = logits_bytes.len() / 4;
                    let mut out = vec![0.0_f32; count];
                    bytemuck::cast_slice_mut::<f32, u8>(&mut out)
                        .copy_from_slice(&logits_bytes[..count * 4]);
                    out
                }
                DType::BF16 => {
                    decode_half_logits(logits_bytes, |bits| bf16::from_bits(bits).to_f32())
                }
                DType::F16 => {
                    decode_half_logits(logits_bytes, |bits| f16::from_bits(bits).to_f32())
                }
                other => {
                    return Err(crate::error::Error::Invariant(format!(
                        "a sanitizer step's logits have unsupported dtype {other:?}"
                    ))
                    .into());
                }
            }
        }
    };

    let mut futures = Vec::new();
    let mut lengths = Vec::new();
    if let Some((future_offset, future_stride, future_width, lengths_offset, lengths_len)) =
        staged.state
    {
        let future_bytes = &raw[future_offset..lengths_offset];
        let lengths_bytes = &raw[lengths_offset..lengths_offset + lengths_len];
        let future_words: &[u32] = bytemuck::cast_slice(future_bytes);
        let length_words: &[i32] = bytemuck::cast_slice(lengths_bytes);
        futures.reserve(step_slots.len());
        lengths.reserve(step_slots.len());
        for &slot in step_slots {
            let slot = u32::try_from(slot).context("a replay slot past u32")?;
            let row = runner.probe_slot_row(slot)?;
            let start = row * future_stride;
            let row_slice = future_words
                .get(start..start + future_width)
                .with_context(|| format!("replay future row {row} out of bounds"))?;
            futures.push(row_slice.to_vec());
            let len_i32 = *length_words
                .get(row)
                .with_context(|| format!("replay length row {row} out of bounds"))?;
            let len = u32::try_from(len_i32).map_err(|_| {
                crate::error::Error::Invariant(format!("slot {slot} holds a length of {len_i32}"))
            })?;
            lengths.push(len);
        }
    }

    Ok(StepOutputs {
        rows,
        chosen,
        logits,
        futures,
        lengths,
        scored,
    })
}

/// Converts a contiguous slice of 16-bit floating-point logits into `Vec<f32>`, fanning out across
/// bounded host threads for multi-row replay steps (e.g. 4 × 248K elements).
fn decode_half_logits(bytes: &[u8], convert: impl Fn(u16) -> f32 + Sync) -> Vec<f32> {
    let pairs = bytes.as_chunks::<2>().0;
    let count = pairs.len();
    let mut out = vec![0.0_f32; count];
    if count < 524_288 {
        for (dst, half) in out.iter_mut().zip(pairs) {
            *dst = convert(u16::from_ne_bytes(*half));
        }
        return out;
    }
    let threads = std::thread::available_parallelism()
        .map_or(1, std::num::NonZeroUsize::get)
        .clamp(1, 8);
    let chunk = count.div_ceil(threads);
    let work = std::sync::Mutex::new(out.chunks_mut(chunk).zip(pairs.chunks(chunk)));
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(threads.saturating_sub(1));
        for _ in 1..threads {
            let work = &work;
            let convert = &convert;
            if let Ok(handle) = std::thread::Builder::new()
                .name("sanitizer-logits".to_owned())
                .spawn_scoped(scope, move || {
                    while let Some((dst_chunk, src_chunk)) = service::lock(work).next() {
                        for (dst, half) in dst_chunk.iter_mut().zip(src_chunk) {
                            *dst = convert(u16::from_ne_bytes(*half));
                        }
                    }
                })
            {
                handles.push(handle);
            }
        }
        // The calling thread also participates so even if all helper spawns fail under tight OS
        // thread limits every chunk still decodes cleanly without panicking.
        while let Some((dst_chunk, src_chunk)) = service::lock(&work).next() {
            for (dst, half) in dst_chunk.iter_mut().zip(src_chunk) {
                *dst = convert(u16::from_ne_bytes(*half));
            }
        }
        for handle in handles {
            let _ = handle.join();
        }
    });
    out
}

fn replaced_paths(keys: &Keys, replaced: &BTreeMap<builder::Key, builder::Key>) -> Vec<String> {
    keys.iter()
        .filter(|(_, entry)| {
            entry
                .split(' ')
                .skip(2)
                .any(|word| builder::Key::parse(word).is_ok_and(|key| replaced.contains_key(&key)))
        })
        .filter_map(|(_, entry)| entry.split(' ').next().map(str::to_owned))
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect()
}

pub(super) fn changed_paths(golden: &Keys, candidate: &Keys) -> Vec<String> {
    let served: BTreeSet<&str> = golden.iter().map(|(_, entry)| entry.as_str()).collect();
    candidate
        .iter()
        .filter(|(_, entry)| !served.contains(entry.as_str()))
        .filter_map(|(_, entry)| entry.split(' ').next().map(str::to_owned))
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect()
}

pub(super) fn judged(options: &GraphOptions) -> GraphOptions {
    let mut judged = options.clone();
    if judged.rejection_sample_method == proto::config::RejectionSampleMethod::Synthetic {
        judged.rejection_sample_method = proto::config::RejectionSampleMethod::Standard;
        judged.synthetic_acceptance_length = None;
    }
    judged
}

pub(super) fn same_model_options(stated: &GraphOptions, golden: &GraphOptions) -> bool {
    stated.num_draft_tokens == golden.num_draft_tokens
        && stated.rejection_sample_method == golden.rejection_sample_method
        && stated.draft_sample_method == golden.draft_sample_method
        && stated.synthetic_acceptance_length == golden.synthetic_acceptance_length
        && stated.drafter == golden.drafter
}

fn target(model_runner: &ModelRunner, options: &GraphOptions) -> Target {
    let mut target = Target::of(model_runner.engine_config(), model_runner.experts());
    target.drafts = options.num_draft_tokens;
    target.rejection_sampling = (
        options.rejection_sample_method,
        options.draft_sample_method,
        options.synthetic_acceptance_length,
    );
    target.drafter = options.drafter.as_ref().map(PathBuf::from);
    target.package.clone_from(&options.package);
    target.builtins.clone_from(&options.builtins);
    target
}

#[cfg(test)]
mod staggered_load_tests {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    use super::*;

    #[test]
    fn staggered_device_init_serializes_devices_in_order_with_pacing() {
        let devices = [DeviceId(0), DeviceId(1), DeviceId(2), DeviceId(3)];
        let pace = IntraStepPace {
            collective_min_launches: 1,
            launch_stride: 1,
            duty_multiplier: 4,
            min_yield: Duration::from_millis(5),
            max_yield: Duration::from_millis(20),
        };
        let mut order = Vec::new();
        let began = Instant::now();
        let results = staggered_device_init(&devices, pace, |device| -> Result<i32, ()> {
            order.push(device.0);
            Ok(device.0)
        });
        let elapsed = began.elapsed();

        assert_eq!(order, vec![0, 1, 2, 3]);
        assert_eq!(results.len(), 4);
        assert!(
            elapsed >= Duration::from_millis(12),
            "expected >= 3 inter-device yields of >= 5ms, got {elapsed:?}"
        );
    }

    #[test]
    fn staggered_module_pacer_serializes_concurrent_ranks_and_enforces_cooldown() {
        let pacer = Arc::new(StaggeredModulePacer::new(
            2,
            Duration::from_millis(6),
            Duration::from_millis(30),
        ));
        let active = Arc::new(AtomicUsize::new(0));
        let peak = Arc::new(AtomicUsize::new(0));
        let completed = Arc::new(AtomicUsize::new(0));

        let began = Instant::now();
        std::thread::scope(|scope| {
            for _ in 0..4 {
                let pacer = Arc::clone(&pacer);
                let active = Arc::clone(&active);
                let peak = Arc::clone(&peak);
                let completed = Arc::clone(&completed);
                scope.spawn(move || {
                    for _ in 0..2 {
                        pacer.run(|| {
                            let now = active.fetch_add(1, Ordering::AcqRel) + 1;
                            peak.fetch_max(now, Ordering::AcqRel);
                            std::thread::sleep(Duration::from_millis(2));
                            active.fetch_sub(1, Ordering::AcqRel);
                            completed.fetch_add(1, Ordering::AcqRel);
                        });
                    }
                });
            }
        });
        let elapsed = began.elapsed();

        assert_eq!(completed.load(Ordering::Acquire), 8);
        assert_eq!(
            peak.load(Ordering::Acquire),
            1,
            "staggered module pacer must allow at most one concurrent GPU module load"
        );
        // 8 serialized loads (2 ms each) with 7 inter-load cooldowns (>= 6 ms each) >= 58 ms.
        assert!(
            elapsed >= Duration::from_millis(45),
            "expected closed-loop cooldown across 8 staggered loads, got {elapsed:?}"
        );
    }

    #[test]
    fn staggered_load_schedule_interleaves_ranks_round_robin_per_key() {
        let per_rank = vec![
            BTreeSet::from(["k0", "k1", "k_only_r0"]),
            BTreeSet::from(["k0", "k1"]),
            BTreeSet::from(["k0", "k1", "k_only_r2"]),
            BTreeSet::from(["k0", "k1"]),
        ];
        let schedule = staggered_load_schedule(&per_rank);
        assert_eq!(
            schedule,
            vec![
                (0, "k0"),
                (1, "k0"),
                (2, "k0"),
                (3, "k0"),
                (0, "k1"),
                (1, "k1"),
                (2, "k1"),
                (3, "k1"),
                (0, "k_only_r0"),
                (2, "k_only_r2"),
            ]
        );
        // Consecutive loads never hammer the same rank back-to-back while multiple ranks share keys.
        for pair in schedule.windows(2) {
            assert_ne!(pair[0].0, pair[1].0);
        }
    }

    #[test]
    fn multi_host_intra_step_pace_uses_symmetric_yield_without_feedback_amplification() {
        let single_host = effective_intra_step_pace_for(Duration::ZERO, false);
        assert_eq!(single_host.duty_multiplier, COLOCATED_DUTY_MULTIPLIER);
        assert_eq!(
            single_host.yield_for(Duration::from_millis(25)),
            COLOCATED_INTRA_STEP_MAX_YIELD
        );

        // Multi-host pacing returns the exact same deterministic yield on both hosts regardless of
        // whether one host waited inside a cross-host collective, preventing anti-phase ping-pong.
        let multi_host = effective_intra_step_pace_for(Duration::ZERO, true);
        assert_eq!(multi_host.duty_multiplier, 0);
        assert_eq!(
            multi_host.yield_for(Duration::from_micros(500)),
            COLOCATED_INTRA_STEP_MIN_YIELD
        );
        assert_eq!(
            multi_host.yield_for(Duration::from_millis(180)),
            COLOCATED_INTRA_STEP_MIN_YIELD
        );

        // SanitizerPacer escalation still raises the symmetric multi-host yield cleanly up to cap.
        let escalated = effective_intra_step_pace_for(Duration::from_millis(64), true);
        assert_eq!(
            escalated.yield_for(Duration::from_millis(180)),
            Duration::from_millis(16)
        );
    }

    /// Candidate `(runner, model, region)` must be dropped
    /// strictly before `forget` executes so tensor leases are gone before VMM flush/free.
    #[test]
    fn release_candidate_replacement_drops_before_forget() {
        use std::sync::Mutex as StdMutex;

        struct DropTag {
            name: &'static str,
            events: Arc<StdMutex<Vec<&'static str>>>,
        }
        impl Drop for DropTag {
            fn drop(&mut self) {
                self.events.lock().unwrap().push(self.name);
            }
        }

        let events = Arc::new(StdMutex::new(Vec::new()));
        let model = DropTag {
            name: "model",
            events: Arc::clone(&events),
        };
        let runner = DropTag {
            name: "runner",
            events: Arc::clone(&events),
        };
        let region = DropTag {
            name: "region",
            events: Arc::clone(&events),
        };
        let had_region =
            release_candidate_replacement(Some((model, runner, Some(region), Vec::new())), |_| {
                events.lock().unwrap().push("forget");
                Ok(())
            })
            .unwrap();
        assert!(had_region);
        let log = events.lock().unwrap().clone();
        assert_eq!(log, vec!["runner", "model", "region", "forget"]);
    }

    /// Dropping `CublasLtWarmupGuard` on an early error return
    /// joins its background thread instead of detaching an orphan warmup thread.
    #[test]
    fn cublaslt_warmup_guard_joins_background_thread_on_early_drop() {
        let finished = Arc::new(AtomicBool::new(false));
        let flag = Arc::clone(&finished);
        let (release_tx, release_rx) = crossbeam_channel::bounded::<()>(0);
        let handle = std::thread::spawn(move || {
            let _ = release_rx.recv();
            flag.store(true, Ordering::SeqCst);
            None
        });
        let releaser = std::thread::spawn(move || {
            // Yield briefly so the main thread enters `CublasLtWarmupGuard::drop` -> `join()`.
            for _ in 0..32 {
                std::thread::yield_now();
            }
            let _ = release_tx.send(());
        });
        {
            let _guard = CublasLtWarmupGuard(Some(handle));
        }
        releaser.join().unwrap();
        assert!(
            finished.load(Ordering::SeqCst),
            "CublasLtWarmupGuard::drop must join its background thread before returning"
        );
    }
}

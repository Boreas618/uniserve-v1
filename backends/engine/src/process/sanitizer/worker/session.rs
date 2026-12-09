//! Sanitizer worker [`Session`]: pinned Gen 0 `GoldenRef` loading, NVML-bounded `PoisonPool`
//! sizing with reclaim-and-retry, candidate verification orchestration, and orderly teardown.

use std::borrow::Cow;
use std::collections::BTreeSet;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{Context as _, Result, anyhow, bail};
use platform::DeviceId;
use proto::config::GraphOptions;

use crate::process::topology::ranks::{Backing, LoadedRank, ModelRunner, load_ranks};
use crate::process::updates::generation::same_modules;
use crate::runner::buckets::{Bucket, Buckets};
use crate::storage::pool::{CacheLayout, KvStorage};

use super::super::group::Peers;
use super::super::numeric_gate::{
    CalibrationBaseline, GateMetrics, GateTally, Verdict, agreement, evaluate_gate,
};
use super::super::poison::{PoisonTampering, build_poison_layout};
use super::super::progress::Progress;
use super::super::published::{Identity, Publisher};
use super::super::replay::{
    BatchLimits, CalibratedPlan, ReplayShape, SuiteOutputs, batch_digest, candidate_buckets,
    select_fitting_batch,
};
use super::super::{SanitizerFrame, SanitizerSpec, VerifyOutcome};
use super::candidate::{
    Build, Candidate, StagedCandidate, build_remodeled_candidates, build_replaced_candidates,
    compare_operators_offline, judged, release_candidates, same_model_options,
};
use super::ipc::{Built, Failure, SanitizerIpc, meeting};
use super::memory::{
    CublasLtWarmup, CublasLtWarmupGuard, LAZY_CUBIN_FIRST_FORWARD_HEADROOM,
    cuda_module_loading_is_lazy, measure_nvml, observed_open_overhead, reserve_outside,
    sanitizer_diagnostic_bytes, sanitizer_fixed_bytes, sanitizer_non_arena_bytes,
    sanitizer_region_bytes, select_batch_with_lazy_headroom, settle_nvml_outside,
    settle_sanitizer_device, settle_sanitizer_devices,
};
use super::modules::{
    discover_open_keys, load_golden_modules_staggered, preload_open_key_modules_staggered,
};
use super::pacing::{effective_intra_step_pace, staggered_device_init};
use super::rank::{
    GoldenRank, init_golden_ranks, open_sanitizer_ranks, reclaim_oversized_ranks, teardown_ranks,
};
use super::replay::{ReplayRun, run_replay_suites};

/// Sanitizer worker session holding pinned Gen 0 `GoldenRef`, the active real [`CalibratedPlan`],
/// the matched-sample `B/2 + B/2` [`CalibrationBaseline`], and the configured `memory_limit`
/// enforced authoritatively by Storage Server `DeviceStorage` (`OutsideBound` + `DeviceBound`).
pub(super) struct Session {
    pub(super) compiler: Arc<crate::modules::kernels::Compiler>,
    pub(super) memory_limit: u64,
    pub(super) ranks: Vec<GoldenRank>,
    pub(super) plan: CalibratedPlan,
    pub(super) shape: ReplayShape,
    pub(super) page: u32,
    pub(super) calibration: CalibrationBaseline,
    pub(super) calibrated: bool,
    pub(super) staged: Option<StagedCandidate>,
    pub(super) identity: Identity,
    pub(super) publisher: Publisher,
    pub(super) inter_step_pause: Duration,
    pub(super) golden_full_elapsed: Duration,
    pub(super) cublaslt: Option<CublasLtWarmup>,
}

impl Session {
    /// Loads pinned Gen 0 `GoldenRef` over zero-copy RO shared weights and builds the real
    /// [`CalibratedPlan`] + `PoisonPool` arena within `spec.memory_limit`.
    pub(super) fn load(spec: &SanitizerSpec, progress: &Progress, peers: &Peers) -> Result<Self> {
        if spec.batches.is_empty() {
            bail!(
                "sanitizer started with zero real ReplayBuffer batches (synthetic fallback is \
                 prohibited)"
            );
        }

        let launch = prepare_golden_launch(spec);
        crate::modules::kernels::serve(&launch)?;

        // Overlap staggered CUDA primary context retention (one GPU at a time with closed-loop
        // pacing so all colocated GPUs never lock the NVIDIA RM driver simultaneously), builder
        // environment/toolchain resolution, and Wasm runner module loading across host threads.
        let ctx_preload = spawn_context_preload(&launch)?;
        let pre_resolved_env = spec.pre_resolved_env.clone();
        let environment = if pre_resolved_env.is_some() {
            None
        } else {
            Some(
                crate::modules::kernels::Syncing::spawn()
                    .context("spawning the sanitizer builder environment's sync")?,
            )
        };

        let model_runner = ModelRunner::of(&launch, None)?;
        let (_preloaded_contexts, preloaded_devices) = collect_preloaded_contexts(ctx_preload)?;

        // Pre-initialize cuBLASLt sequentially with closed-loop pacing across preloaded GPUs
        // overlapped with module pre-load and `load_ranks` so driver/cuBLASLt memory is resident
        // and measured accurately before `PoisonPool` sizing. The RAII guard joins and destroys
        // handles cleanly if any step before `finish()` returns an error.
        let cublaslt_warmup = CublasLtWarmupGuard::spawn(preloaded_devices.clone());
        let compiler = crate::modules::kernels::start(&launch, false, || match pre_resolved_env {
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

        let raw_ranks = model_runner.ranks()?;
        if raw_ranks.is_empty() {
            bail!("the sanitizer's launch places no rank on this host");
        }
        let expert_union = raw_ranks.iter().any(|rank| rank.union().is_some());
        let (shape_draft, page, served, slots) =
            build_shape_and_buckets(spec, &model_runner, &launch, expert_union)?;
        let model_runners: Vec<ModelRunner> = raw_ranks
            .into_iter()
            .map(|rank| rank.with_slots(slots + 1).with_buckets(served.clone()))
            .collect();

        let mut loaded =
            load_golden_ranks(spec, &launch, &compiler, model_runners, &preloaded_devices)?;
        let cublaslt = cublaslt_warmup.finish();
        let loaded_devices: Vec<DeviceId> = loaded
            .iter()
            .filter_map(|rank| rank.model_runner.device())
            .collect();
        settle_sanitizer_devices(&loaded_devices);

        let memory_limit = spec.memory_limit;
        let baselines = measure_post_warmup_baselines(&loaded, memory_limit)?;

        let vocabulary = loaded[0].text()?.model.vocabulary();
        let shape = ReplayShape {
            vocabulary,
            ..shape_draft
        };
        let first_rank = loaded
            .iter()
            .map(|rank| rank.model_runner.rank())
            .min()
            .unwrap_or_default();
        let publisher = Publisher::new(spec.storage.clone(), first_rank);
        let inter_step_pause = Duration::from_millis(spec.inter_step_pause_ms);

        let mut sizer = PoisonPoolSizer::new(spec, baselines);
        let (ranks, plan, golden_full_elapsed) =
            sizer.size_and_warm(spec, &mut loaded, &shape, page, progress, peers)?;

        let identity = Identity {
            checkpoint: loaded[0].model_runner.checkpoint().display().to_string(),
            format: format!(
                "{}:{:?}",
                launch.engine_config.load.format, launch.engine_config.model.dtype
            ),
            batch_digest: batch_digest(&plan.batch),
            layout: super::super::published::layout(&launch.engine_config.parallel),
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
    pub(super) fn settle_sanitizer_memory(&self) {
        let devices: Vec<DeviceId> = self.ranks.iter().map(|rank| rank.device).collect();
        settle_sanitizer_devices(&devices);
    }

    /// Verifies candidate generation `generation` (`stated`) directly against pinned Gen 0
    /// `GoldenRef` (`golden`) using `PoisonPool` (`0x7FC0_0000`) and matched-sample `B/2`
    /// self-calibrated [`evaluate_gate`].
    ///
    /// Per-operator `compare_operators` runs ONLY offline after a `NumericGate` refusal.
    pub(super) fn verify(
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
                let diag = compare_operators_offline(
                    &mut self.ranks,
                    &self.compiler,
                    &self.plan.full,
                    &mut staged,
                    self.memory_limit,
                    peers,
                );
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
            true => build_replaced_candidates(
                &mut self.ranks,
                &self.compiler,
                generation,
                &sources,
                self.memory_limit,
            )?,
            false => build_remodeled_candidates(
                &mut self.ranks,
                &self.compiler,
                &self.plan.full.buckets,
                generation,
                (&sources, stated),
                self.memory_limit,
            )?,
        };
        Ok(Build { candidates })
    }

    fn give_back(&self, candidates: Vec<Candidate>) -> std::result::Result<(), Failure> {
        release_candidates(
            &self.ranks,
            &self.compiler,
            candidates,
            true,
            "release_candidate_activation_region",
            self.memory_limit,
        )
    }

    fn discard_staged(&mut self) -> std::result::Result<(), Failure> {
        if let Some(staged) = self.staged.take() {
            release_candidates(
                &self.ranks,
                &self.compiler,
                staged.candidates,
                false,
                "discard_staged_activation_region",
                self.memory_limit,
            )?;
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
            ReplayRun {
                phase: "candidate_full",
                pause,
                verify_poison: true,
            },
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

    /// Performs orderly userspace teardown of every rank's GPU resources so the NVIDIA driver
    /// does not perform a blocking bulk process-exit teardown of CUDA contexts, NVLS
    /// communicators, and imported VMM mappings while live serving runs.
    ///
    /// When `poisoned` is true (a rank suffered a sticky hardware GPU fault), skips collective
    /// `ncclCommDestroy` so teardown cannot hang on a faulted context, while still releasing
    /// outside-quota ledger reservations cleanly.
    pub(super) fn teardown(mut self, poisoned: bool) {
        let began = Instant::now();
        let _ = self.discard_staged();
        let ranks = std::mem::take(&mut self.ranks);
        teardown_ranks(ranks, self.memory_limit, poisoned);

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

impl Drop for Session {
    fn drop(&mut self) {
        // If `Session` unwinds without an explicit `Session::teardown` call (e.g. a broken IPC
        // send), drop any staged candidate runners first so cloned transport region leases clear
        // before tearing down the golden ranks' expert-exchange transports in parallel.
        self.staged = None;
        let ranks = std::mem::take(&mut self.ranks);
        if !ranks.is_empty() {
            teardown_ranks(ranks, self.memory_limit, false);
            let _ = platform::reclaim::flush();
        }
    }
}

/// RAII guard that runs a collective teardown closure on `items` if dropped before [`Self::take`],
/// preventing sequential main-thread drops of expert-union transports on early `?` error returns.
struct TeardownGuard<T, F: FnOnce(Vec<T>)> {
    items: Vec<T>,
    teardown: Option<F>,
}

impl<T, F: FnOnce(Vec<T>)> TeardownGuard<T, F> {
    fn new(items: Vec<T>, teardown: F) -> Self {
        Self {
            items,
            teardown: Some(teardown),
        }
    }

    fn take(mut self) -> Vec<T> {
        self.teardown = None;
        std::mem::take(&mut self.items)
    }
}

impl<T, F: FnOnce(Vec<T>)> std::ops::Deref for TeardownGuard<T, F> {
    type Target = [T];

    fn deref(&self) -> &Self::Target {
        &self.items
    }
}

impl<T, F: FnOnce(Vec<T>)> std::ops::DerefMut for TeardownGuard<T, F> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.items
    }
}

impl<T, F: FnOnce(Vec<T>)> Drop for TeardownGuard<T, F> {
    fn drop(&mut self) {
        if let Some(teardown) = self.teardown.take() {
            let items = std::mem::take(&mut self.items);
            if !items.is_empty() {
                teardown(items);
            }
        }
    }
}

/// Stateful controller for the NVML-bounded `PoisonPool` sizing and first-forward reclaim-and-retry
/// loop during [`Session::load`].
///
/// Tracks per-rank post-warmup baselines, observed non-arena open overhead, and strictly descending
/// `(rows, total_tokens, arena_bytes)` retry caps so first-forward CUDA/cuBLASLt lazy runtime
/// initialization stays strictly within `sanitizer_config.memory_limit` with zero estimation.
struct PoisonPoolSizer {
    memory_limit: u64,
    prefer_verbatim: bool,
    baselines: Vec<u64>,
    measured_open_overheads: Vec<u64>,
    max_rows_cap: Option<usize>,
    max_tokens_cap: Option<usize>,
    prev_attempt: Option<(usize, usize, u64)>,
}

impl PoisonPoolSizer {
    fn new(spec: &SanitizerSpec, baselines: Vec<u64>) -> Self {
        let count = baselines.len();
        Self {
            memory_limit: spec.memory_limit,
            // When comparing against a predecessor epoch's published `GoldenRef`, prefer narrowing
            // verbatim row counts (`0..k`, matching `is_verbatim_row_prefix`) over prefix trimming,
            // which alters prompt tokens and forces `Uncompared("rebuilding GoldenRef")`.
            prefer_verbatim: crate::process::topology::ranks::beside(&spec.launch).is_some(),
            baselines,
            measured_open_overheads: vec![0; count],
            max_rows_cap: None,
            max_tokens_cap: None,
            prev_attempt: None,
        }
    }

    fn agreed_avail(&self, peers: &Peers) -> Result<u64> {
        let min_avail_bytes = self
            .baselines
            .iter()
            .zip(&self.measured_open_overheads)
            .map(|(&baseline, &overhead)| {
                self.memory_limit
                    .saturating_sub(baseline.saturating_add(overhead))
            })
            .min()
            .unwrap_or(0);
        peers
            .agree(min_avail_bytes, |parts| {
                parts.into_iter().min().unwrap_or(0)
            })
            .map_err(|failure| anyhow!(failure.reason))
    }

    fn size_and_warm(
        &mut self,
        spec: &SanitizerSpec,
        loaded: &mut [LoadedRank],
        shape: &ReplayShape,
        page: u32,
        progress: &Progress,
        peers: &Peers,
    ) -> Result<(Vec<GoldenRank>, CalibratedPlan, Duration)> {
        let layout = Arc::clone(service::lock(&loaded[0].text()?.cache).layout());
        let inter_step_pause = Duration::from_millis(spec.inter_step_pause_ms);
        let meta_caches: Vec<Arc<Mutex<KvStorage>>> = loaded
            .iter()
            .map(|rank| Ok(Arc::clone(&rank.text()?.cache)))
            .collect::<Result<Vec<_>>>()?;
        let base_model_runners: Vec<ModelRunner> = loaded
            .iter()
            .map(|rank| rank.model_runner.clone())
            .collect();

        loop {
            let agreed_avail = self.agreed_avail(peers)?;
            let non_arena_for_plan = |selected_slots: u32, selected_buckets: &[Bucket]| -> u64 {
                sanitizer_non_arena_bytes(loaded, selected_slots, selected_buckets)
            };
            let effective_replay_tokens = self
                .max_tokens_cap
                .map_or(spec.replay_tokens, |cap| spec.replay_tokens.min(cap));
            let lazy_headroom = if self.prev_attempt.is_none() && cuda_module_loading_is_lazy() {
                LAZY_CUBIN_FIRST_FORWARD_HEADROOM
            } else {
                0
            };
            let (selected_batch, sizing_avail) = select_batch_with_lazy_headroom(
                &spec.batches,
                &layout,
                shape,
                BatchLimits {
                    max_replay_tokens: effective_replay_tokens,
                    max_rows_cap: self.max_rows_cap,
                    avail_bytes: agreed_avail,
                    prefer_verbatim: self.prefer_verbatim,
                },
                lazy_headroom,
                non_arena_for_plan,
            )
            .ok_or_else(|| {
                anyhow!(
                    "no real ReplayBuffer batch fits within sanitizer_config.memory_limit \
                     ({} bytes; available budget {agreed_avail} bytes, max_rows_cap={:?}, \
                     max_tokens_cap={:?}) and replay_tokens ({})",
                    spec.memory_limit,
                    self.max_rows_cap,
                    self.max_tokens_cap,
                    spec.replay_tokens
                )
            })?;
            let plan = CalibratedPlan::build(&selected_batch, shape, page)?;
            let selected_slots = plan.full.slots + 1;
            let selected_non_arena = non_arena_for_plan(selected_slots, &plan.all_buckets);
            let unit = crate::storage::pool::layout::MAX_ALIGN;
            let arena_budget =
                (sizing_avail.saturating_sub(selected_non_arena) / unit).saturating_mul(unit);
            let poison_layout = build_poison_layout(&layout, &plan.full.pages, Some(arena_budget));
            let memories = open_sanitizer_ranks(
                loaded,
                selected_slots,
                poison_layout.total_bytes,
                &plan.all_buckets,
                &self.baselines,
                self.memory_limit,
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

            let watches = loaded
                .iter()
                .map(|rank| progress.watch(rank.model_runner.rank() as usize))
                .collect();
            let memory_limit = self.memory_limit;
            let mut ranks = TeardownGuard::new(
                init_golden_ranks(loaded, memories, watches, &plan.full.pages, arena_budget)?,
                move |ranks| {
                    teardown_ranks(ranks, memory_limit, false);
                    let _ = platform::reclaim::flush();
                },
            );

            // Execute `golden_full` to warm all first-launch CUDA/cuBLASLt runtime handles,
            // check bystander `PoisonPool` integrity on the Gen 0 baseline, and verify exact
            // post-forward NVML storage stays strictly within `memory_limit`.
            let full_began = Instant::now();
            let full_outputs = run_replay_suites(
                &mut ranks,
                None,
                &plan.full,
                None,
                ReplayRun {
                    phase: "golden_full",
                    pause: inter_step_pause,
                    verify_poison: true,
                },
            )?;
            let full_elapsed = full_began.elapsed();

            let mut local_measured: Vec<(DeviceId, Option<u64>)> = Vec::with_capacity(ranks.len());
            let mut local_over: Option<u64> = None;
            for (rank, loaded_rank) in ranks.iter().zip(loaded.iter()) {
                let measured = measure_nvml(rank.device, "after_golden_full")?;
                // Reserve room for the exact profiled offline per-operator diagnostic scratch
                // (`shadow_peak`) so post-rejection `compare_rank_offline` stays strictly within
                // `memory_limit` without estimation or limit relaxation.
                let rank_diag = sanitizer_diagnostic_bytes(loaded_rank, &plan.full.buckets);
                if let Some(bytes) = measured {
                    let peak_with_diag = bytes.saturating_add(rank_diag);
                    if peak_with_diag > self.memory_limit {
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
                let already_retried_shape = self
                    .prev_attempt
                    .is_some_and(|(rows, tokens, _)| rows == prev_rows && tokens == prev_tokens);
                if prev_rows > 1 || prev_tokens > 1 || !already_retried_shape {
                    tracing::info!(
                        prev_rows,
                        prev_tokens,
                        prev_arena,
                        peak_nvml,
                        limit = self.memory_limit,
                        "first-forward NVML plus exact offline diagnostic scratch exceeded sanitizer_config.memory_limit; reclaiming PoisonPool/runner and retrying with exact measured baseline"
                    );
                    reclaim_oversized_ranks(
                        ranks.take(),
                        loaded,
                        &meta_caches,
                        &base_model_runners,
                    );
                    platform::reclaim::flush()
                        .context("flushing reclaimed sanitizer PoisonPool/runner allocations")?;
                    self.remeasure_after_reclaim(
                        loaded,
                        &local_measured,
                        selected_slots,
                        prev_arena,
                        &plan.all_buckets,
                    )?;
                    if self.advance_retry_caps(
                        spec,
                        loaded,
                        (&layout, shape, &plan),
                        (prev_arena, selected_non_arena, already_retried_shape),
                        peers,
                    )? {
                        continue;
                    }
                    // No smaller layout or row count remains: report exact measured failure cleanly.
                    for (rank, &(_, measured)) in loaded.iter().zip(&local_measured) {
                        if let Some(bytes) = measured {
                            let device = rank
                                .model_runner
                                .device()
                                .context("a sanitizer rank serves no device")?;
                            reserve_outside(
                                rank.client.as_deref(),
                                device,
                                bytes,
                                self.memory_limit,
                            )?;
                        }
                    }
                    bail!(
                        "sanitizer exceeded sanitizer_config.memory_limit ({} bytes; \
                         peak {peak_nvml}) even at minimum row count and compact PoisonPool guards",
                        self.memory_limit
                    );
                }
            }

            // Settle driver-attributed bytes into `Item::Sanitizer` in parallel across devices
            // and record exact post-forward NVML into `DeviceStorage` (enforcing `OutsideBound`).
            let devices: Vec<DeviceId> = local_measured.iter().map(|&(device, _)| device).collect();
            settle_sanitizer_devices(&devices);
            for (rank, (_, measured)) in ranks.iter().zip(local_measured) {
                if let Some(bytes) = measured {
                    reserve_outside(
                        rank.client.as_deref(),
                        rank.device,
                        bytes,
                        self.memory_limit,
                    )?;
                }
            }
            for (rank, (outputs, poison)) in ranks.iter_mut().zip(full_outputs) {
                rank.golden_outputs = outputs;
                rank.golden_poison = poison;
            }
            return Ok((ranks.take(), plan, full_elapsed));
        }
    }

    fn remeasure_after_reclaim(
        &mut self,
        loaded: &[LoadedRank],
        local_measured: &[(DeviceId, Option<u64>)],
        selected_slots: u32,
        prev_arena: u64,
        all_buckets: &[Bucket],
    ) -> Result<()> {
        for (idx, ((rank, baseline_slot), overhead_slot)) in loaded
            .iter()
            .zip(self.baselines.iter_mut())
            .zip(self.measured_open_overheads.iter_mut())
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
                self.memory_limit,
            )?;
            *baseline_slot = post_reclaim.unwrap_or(0);
            let prev_fixed = sanitizer_fixed_bytes(rank, selected_slots).unwrap_or(0);
            let prev_region =
                sanitizer_region_bytes(rank, selected_slots, all_buckets).unwrap_or(0);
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
                available = self
                    .memory_limit
                    .saturating_sub(baseline_slot.saturating_add(*overhead_slot)),
                limit = self.memory_limit,
                "sanitizer reclaimed oversized PoisonPool/runner and measured exact post-driver-init baseline"
            );
        }
        Ok(())
    }

    /// Strictly descends `(rows, total_tokens, arena_bytes)`:
    /// 1. First keep `(prev_rows, prev_tokens)` if a strictly smaller compact `PoisonPool` now fits
    ///    (preserving `batch_digest`);
    /// 2. Else if `prefer_verbatim` and `prev_rows > 1`, narrow row count to `prev_rows - 1`;
    /// 3. Else keep `prev_rows` with a strictly shorter real prefix window if one fits under
    ///    `next_agreed_avail` (preserving `B/2` batch width, e.g. `4`);
    /// 4. Else drop row count to `prev_rows - 1` with untrimmed prefix budget.
    fn advance_retry_caps(
        &mut self,
        spec: &SanitizerSpec,
        loaded: &[LoadedRank],
        (layout, shape, plan): (&CacheLayout, &ReplayShape, &CalibratedPlan),
        (prev_arena, selected_non_arena, already_retried_shape): (u64, u64, bool),
        peers: &Peers,
    ) -> Result<bool> {
        let prev_rows = plan.batch.rows.len();
        let prev_tokens = plan.batch.total_tokens();
        let next_agreed_avail = self.agreed_avail(peers)?;
        let local_compact_fits = !already_retried_shape
            && next_agreed_avail
                .checked_sub(selected_non_arena)
                .is_some_and(|budget| {
                    let unit = crate::storage::pool::layout::MAX_ALIGN;
                    let aligned_budget = (budget / unit).saturating_mul(unit);
                    let compact =
                        build_poison_layout(layout, &plan.full.pages, Some(aligned_budget));
                    let aligned = compact.total_bytes.div_ceil(unit).saturating_mul(unit);
                    compact.total_bytes < prev_arena && aligned <= aligned_budget
                });
        let local_shorter_prefix_fits = prev_tokens > 1
            && select_fitting_batch(
                &spec.batches,
                layout,
                shape,
                BatchLimits {
                    max_replay_tokens: spec.replay_tokens.min(prev_tokens - 1),
                    max_rows_cap: Some(prev_rows),
                    avail_bytes: next_agreed_avail,
                    prefer_verbatim: false,
                },
                |selected_slots, selected_buckets| {
                    sanitizer_non_arena_bytes(loaded, selected_slots, selected_buckets)
                },
            )
            .is_some_and(|cand| cand.rows.len() == prev_rows && cand.total_tokens() < prev_tokens);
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
            self.prev_attempt = Some((prev_rows, prev_tokens, prev_arena));
            self.max_rows_cap = Some(prev_rows);
            self.max_tokens_cap = Some(prev_tokens);
            return Ok(true);
        }
        let next_cap = prev_rows.saturating_sub(1);
        if self.prefer_verbatim && next_cap >= 1 {
            self.prev_attempt = Some((prev_rows, prev_tokens, prev_arena));
            self.max_rows_cap = Some(next_cap);
            self.max_tokens_cap = None;
            return Ok(true);
        }
        if shorter_prefix_fits {
            self.prev_attempt = Some((prev_rows, prev_tokens, prev_arena));
            self.max_rows_cap = Some(prev_rows);
            self.max_tokens_cap = Some(prev_tokens - 1);
            return Ok(true);
        }
        if next_cap >= 1 {
            self.prev_attempt = Some((prev_rows, prev_tokens, prev_arena));
            self.max_rows_cap = Some(next_cap);
            self.max_tokens_cap = None;
            return Ok(true);
        }
        Ok(false)
    }
}

fn prepare_golden_launch(spec: &SanitizerSpec) -> proto::config::EngineArgs {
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
    launch
}

type PreloadedContextsHandle =
    std::thread::JoinHandle<Vec<(DeviceId, platform::Result<platform::PrimaryContext>)>>;

fn spawn_context_preload(
    launch: &proto::config::EngineArgs,
) -> Result<Option<PreloadedContextsHandle>> {
    let preload_ordinals: Vec<DeviceId> = launch
        .devices
        .iter()
        .filter_map(|&ordinal| i32::try_from(ordinal).ok().map(DeviceId))
        .collect();
    if preload_ordinals.is_empty() {
        return Ok(None);
    }
    let pace = effective_intra_step_pace(Duration::ZERO);
    let handle = std::thread::Builder::new()
        .name("sanitizer-ctx-preload".to_owned())
        .spawn(move || {
            staggered_device_init(&preload_ordinals, pace, |device| {
                platform::PrimaryContext::retain(device)
            })
        })
        .context("spawning sanitizer CUDA primary context preload thread")?;
    Ok(Some(handle))
}

fn collect_preloaded_contexts(
    ctx_preload: Option<PreloadedContextsHandle>,
) -> Result<(Vec<platform::PrimaryContext>, Vec<DeviceId>)> {
    let preloaded_results = match ctx_preload {
        Some(handle) => handle
            .join()
            .map_err(|_| anyhow!("sanitizer CUDA primary context preload panicked"))?,
        None => Vec::new(),
    };
    let mut contexts = Vec::with_capacity(preloaded_results.len());
    let mut devices = Vec::with_capacity(preloaded_results.len());
    for (device, outcome) in preloaded_results {
        match outcome {
            Ok(ctx) => {
                contexts.push(ctx);
                devices.push(device);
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
    Ok((contexts, devices))
}

fn build_shape_and_buckets(
    spec: &SanitizerSpec,
    model_runner: &ModelRunner,
    launch: &proto::config::EngineArgs,
    expert_union: bool,
) -> Result<(ReplayShape, u32, Buckets, u32)> {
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
        expert_union,
    };
    let page = model_runner.page_tokens();

    // Pre-profile the exact union of buckets for every candidate real batch (and its halved
    // shrink sizes) so any batch chosen by `select_fitting_batch` under `agreed_avail` is
    // guaranteed to have profiled graphs on every rank. When `expert_union` is true, every
    // replay bucket carries its exact per-step exchange capacity (`tokens.max(1)`) directly and
    // serving's `expert_join` buckets are omitted so `ModelRunner::join_union` preserves the
    // compact replay shapes without expanding to serving capacity tiers.
    let (buckets, slots) = candidate_buckets(&spec.batches, &shape_draft, page)?;
    Ok((shape_draft, page, Buckets::new(buckets), slots))
}

fn load_golden_ranks(
    spec: &SanitizerSpec,
    launch: &proto::config::EngineArgs,
    compiler: &crate::modules::kernels::Compiler,
    model_runners: Vec<ModelRunner>,
    preloaded_devices: &[DeviceId],
) -> Result<Vec<LoadedRank>> {
    let open_keys = discover_open_keys(&model_runners);
    if open_keys.as_ref().is_some_and(BTreeSet::is_empty) {
        // Universal fast path: `load_model_weights` launches no kernels, so let `load_ranks`
        // form the real NCCL/symmetric communicators and profile the exact sanitizer keys
        // without loading any CUDA module, then stagger-load 100% of those exact keys one
        // `(module, device)` pair at a time under `sanitizer_module_pacer`.
        let mut loaded = load_ranks(
            model_runners,
            Backing::Sanitizer {
                storage: &spec.storage,
                compiler: None,
                engine_id: super::super::SANITIZER_ENGINE_ID,
            },
            launch,
            meeting(spec)?,
        )?;
        load_golden_modules_staggered(compiler, &mut loaded)?;
        Ok(loaded)
    } else {
        preload_open_key_modules_staggered(
            compiler,
            &model_runners,
            launch,
            preloaded_devices,
            open_keys,
        );
        let loaded = load_ranks(
            model_runners,
            Backing::Sanitizer {
                storage: &spec.storage,
                compiler: Some(compiler),
                engine_id: super::super::SANITIZER_ENGINE_ID,
            },
            launch,
            meeting(spec)?,
        )?;
        // Drop any pre-loaded image not retained by `Backing::Sanitizer`'s `rank.kernels`
        // before measuring exact post-warmup NVML baseline and sizing `PoisonPool`.
        let _ = compiler.release_unused_images();
        Ok(loaded)
    }
}

fn measure_post_warmup_baselines(loaded: &[LoadedRank], memory_limit: u64) -> Result<Vec<u64>> {
    let mut baselines: Vec<u64> = Vec::with_capacity(loaded.len());
    for rank in loaded {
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
    Ok(baselines)
}

#[cfg(test)]
mod tests {
    use std::sync::Barrier;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::super::rank::run_rank_tasks;
    use super::TeardownGuard;

    #[test]
    fn teardown_guard_runs_parallel_collective_release_on_error_and_skips_when_taken() {
        const RANKS: usize = 4;
        let released = AtomicUsize::new(0);
        let barrier = Barrier::new(RANKS);

        // Early error path: dropping the guard without calling `take()` runs the parallel
        // teardown closure so all 4 ranks meet on the collective release barrier concurrently.
        let err_path = || -> anyhow::Result<()> {
            let _guard = TeardownGuard::new((0..RANKS).collect(), |ranks| {
                run_rank_tasks(ranks, "guard-test", |_| {
                    barrier.wait();
                    released.fetch_add(1, Ordering::Relaxed);
                });
            });
            anyhow::bail!("simulated replay failure");
        };
        assert!(err_path().is_err());
        assert_eq!(released.load(Ordering::Relaxed), RANKS);

        // Success / reclaim handoff path: `take()` disarms the guard so teardown never runs twice.
        let spurious = AtomicUsize::new(0);
        let guard = TeardownGuard::new((0..RANKS).collect(), |ranks| {
            spurious.fetch_add(ranks.len(), Ordering::Relaxed);
        });
        let taken = guard.take();
        assert_eq!(taken.len(), RANKS);
        assert_eq!(spurious.load(Ordering::Relaxed), 0);
    }
}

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
use crate::runner::buckets::{Bucket, Buckets, rank_sharded_order};
use crate::runner::{Forward, Runner};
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
use super::super::turnstile::TurnstileClient;
use super::super::{SanitizerFrame, SanitizerSpec, VerifyOutcome};
use super::candidate::{
    Build, Candidate, StagedCandidate, build_remodeled_candidates, build_replaced_candidates,
    compare_operators_offline, judged, release_candidates, same_model_options,
};
use super::ipc::{Built, Failure, SanitizerIpc, meeting};
use super::memory::{
    measure_nvml, observed_open_overhead, reserve_outside, sanitizer_diagnostic_bytes,
    sanitizer_fixed_bytes, sanitizer_non_arena_bytes, sanitizer_region_bytes, settle_nvml_outside,
    settle_sanitizer_device, settle_sanitizer_devices, vmm_granularity,
};
use super::modules::{discover_open_keys, load_golden_modules, preload_open_key_modules};
use super::rank::{
    GoldenRank, init_golden_ranks, open_sanitizer_ranks, reclaim_oversized_ranks, spawn_rank,
    teardown_ranks,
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
    pub(super) golden_full_elapsed: Duration,
    pub(super) turnstile: Option<Arc<TurnstileClient>>,
    pub(super) step_timeout: Duration,
}

impl Session {
    /// Loads pinned Gen 0 `GoldenRef` over zero-copy RO shared weights and builds the real
    /// [`CalibratedPlan`] + `PoisonPool` arena within `spec.memory_limit`.
    pub(super) fn load(
        spec: &SanitizerSpec,
        progress: &Progress,
        peers: &Peers,
        turnstile: Option<Arc<TurnstileClient>>,
    ) -> Result<Self> {
        if spec.batches.is_empty() {
            bail!(
                "sanitizer started with zero real ReplayBuffer batches (synthetic fallback is \
                 prohibited)"
            );
        }

        let launch = prepare_golden_launch(spec);
        crate::modules::kernels::serve(&launch)?;

        let pre_resolved_env = spec.pre_resolved_env.clone();
        let environment = if pre_resolved_env.is_some() {
            None
        } else {
            Some(
                crate::modules::kernels::Syncing::spawn(launch.engine_config.builder.clone())
                    .context("spawning the sanitizer builder environment's sync")?,
            )
        };

        let model_runner = ModelRunner::of(&launch, None)?;
        let (_preloaded_contexts, preloaded_devices) = retain_primary_contexts(&launch)?;

        let compiler = crate::modules::kernels::start(&launch, false, || match pre_resolved_env {
            Some((env, mut toolchain)) => {
                toolchain.rebuild_identities();
                Ok((env, toolchain))
            }
            None => match environment {
                Some(syncing) => syncing.wait(),
                None => crate::modules::kernels::environment(&launch.engine_config.builder),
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

        let step_timeout = spec.launch.engine_config.sanitizer.timeout;
        let turnstile_arg = turnstile.as_deref().map(|client| (client, step_timeout));
        let (ranks, plan, golden_full_elapsed) = size_and_warm_golden(
            spec,
            baselines,
            &mut loaded,
            (&shape, page),
            progress,
            peers,
            turnstile_arg,
        )?;

        let identity = Identity {
            checkpoint: loaded[0].model_runner.checkpoint().display().to_string(),
            format: format!(
                "{}:{:?}",
                launch.engine_config.load.format, launch.engine_config.model.dtype
            ),
            batch_digest: batch_digest(&plan.batch),
            layout: super::super::published::layout(&launch.engine_config),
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
            golden_full_elapsed,
            turnstile,
            step_timeout,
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

        let metrics = self.compare_staged(tolerance, peers)?;
        let verdict = evaluate_gate(&metrics, tolerance);

        // Demoted per-operator diagnostic: runs ONLY offline after a NumericGate refusal (and
        // never when admitted, so cross-operator fusions like Qwen3.6 `route_lin` pass naturally).
        let operator_began = Instant::now();
        let operator = if matches!(verdict, Verdict::Refused(_))
            && metrics.poison_tampered_bytes == 0
            && decided.changed
        {
            if let Some(mut staged) = self.staged.take() {
                let turnstile = self
                    .turnstile
                    .as_deref()
                    .map(|client| (client, self.step_timeout));
                let diag = compare_operators_offline(
                    &mut self.ranks,
                    &self.compiler,
                    &self.plan.full,
                    &mut staged,
                    self.memory_limit,
                    peers,
                    turnstile,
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
        peers: &Peers,
    ) -> std::result::Result<GateMetrics, Failure> {
        let Some(mut staged) = self.staged.take() else {
            return Err(Failure::clean("no candidate is staged"));
        };
        let turnstile = self
            .turnstile
            .as_deref()
            .map(|client| (client, self.step_timeout));
        // Pre-plan all candidate replay buckets (cubin lazy-load, cuBLASLt heuristic/plan
        // selection, attention runner init) on each rank's least-priority planning stream outside
        // the replay GPU step, passively gating every bucket's GPU plan kernels behind
        // `TurnstileClient::wait_idle` so non-MPS plan work never collides with live serving.
        preplan_candidate_ranks(
            &mut self.ranks,
            &mut staged.candidates,
            &self.plan.full.buckets,
            turnstile,
        );
        let suite_began = Instant::now();
        let results = run_replay_suites(
            &mut self.ranks,
            Some(&mut staged.candidates),
            &self.plan.full,
            None,
            ReplayRun {
                phase: "candidate_full",
                verify_poison: true,
            },
            turnstile,
            peers,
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

/// Sizes the sanitizer `PoisonPool` within `spec.memory_limit`, opens ranks, runs the Gen 0
/// `golden_full` pass, and reclaims/retries with exact measured NVML baselines if first-forward
/// driver initialization exceeds `spec.memory_limit`.
fn size_and_warm_golden(
    spec: &SanitizerSpec,
    mut baselines: Vec<u64>,
    loaded: &mut [LoadedRank],
    (shape, page): (&ReplayShape, u32),
    progress: &Progress,
    peers: &Peers,
    turnstile: Option<(&TurnstileClient, Duration)>,
) -> Result<(Vec<GoldenRank>, CalibratedPlan, Duration)> {
    let memory_limit = spec.memory_limit;
    // When comparing against a predecessor epoch's published `GoldenRef`, prefer narrowing
    // verbatim row counts (`0..k`, matching `is_verbatim_row_prefix`) over prefix trimming,
    // which alters prompt tokens and forces `Uncompared("rebuilding GoldenRef")`.
    let prefer_verbatim = crate::process::topology::ranks::beside(&spec.launch).is_some();
    let mut measured_open_overheads = vec![0_u64; baselines.len()];
    let mut max_rows_cap: Option<usize> = None;
    let mut max_tokens_cap: Option<usize> = None;
    let mut prev_attempt: Option<(usize, usize, u64)> = None;

    let layout = Arc::clone(service::lock(&loaded[0].text()?.cache).layout());
    let meta_caches: Vec<Arc<Mutex<KvStorage>>> = loaded
        .iter()
        .map(|rank| Ok(Arc::clone(&rank.text()?.cache)))
        .collect::<Result<Vec<_>>>()?;
    let base_model_runners: Vec<ModelRunner> = loaded
        .iter()
        .map(|rank| rank.model_runner.clone())
        .collect();

    loop {
        let agreed_avail =
            agreed_avail_bytes(memory_limit, &baselines, &measured_open_overheads, peers)?;
        let non_arena_for_plan = |selected_slots: u32, selected_buckets: &[Bucket]| -> u64 {
            sanitizer_non_arena_bytes(loaded, selected_slots, selected_buckets)
        };
        let effective_replay_tokens =
            max_tokens_cap.map_or(spec.replay_tokens, |cap| spec.replay_tokens.min(cap));
        let selected_batch = select_fitting_batch(
            &spec.batches,
            &layout,
            shape,
            BatchLimits {
                max_replay_tokens: effective_replay_tokens,
                max_rows_cap,
                avail_bytes: agreed_avail,
                prefer_verbatim,
            },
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
        let plan = CalibratedPlan::build(&selected_batch, shape, page)?;
        let selected_slots = plan.full.slots + 1;
        let selected_non_arena = non_arena_for_plan(selected_slots, &plan.all_buckets);
        let unit = crate::storage::pool::layout::MAX_ALIGN;
        let arena_budget =
            (agreed_avail.saturating_sub(selected_non_arena) / unit).saturating_mul(unit);
        let poison_layout = build_poison_layout(&layout, &plan.full.pages, Some(arena_budget));
        let memories = open_sanitizer_ranks(
            loaded,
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

        let watches = loaded
            .iter()
            .map(|rank| progress.watch(rank.model_runner.rank() as usize))
            .collect();
        let mut ranks = TeardownGuard::new(
            init_golden_ranks(loaded, memories, watches, &plan.full.pages, arena_budget)?,
            move |ranks| {
                teardown_ranks(ranks, memory_limit, false);
                let _ = platform::reclaim::flush();
            },
        );

        // Pre-plan all unique replay buckets (`full` + `halves`) on each rank's least-priority
        // planning stream outside the replay GPU step, passively gating every bucket's GPU plan
        // kernels behind `TurnstileClient::wait_idle` so non-MPS cubin loading and cuBLASLt
        // `fastest()` benchmarking never run while live serving is active on the same GPUs.
        preplan_golden_ranks(&mut ranks, &plan.all_buckets, memory_limit, turnstile);

        // Execute `golden_full` to warm first-launch driver handles, check bystander `PoisonPool`
        // integrity on the Gen 0 baseline, and verify exact post-forward NVML storage stays
        // strictly within `memory_limit`.
        let full_began = Instant::now();
        let full_outputs = run_replay_suites(
            &mut ranks,
            None,
            &plan.full,
            None,
            ReplayRun {
                phase: "golden_full",
                verify_poison: true,
            },
            turnstile,
            peers,
        )?;
        let full_elapsed = full_began.elapsed();

        let mut local_measured: Vec<(DeviceId, Option<u64>)> = Vec::with_capacity(ranks.len());
        let mut local_over: Option<u64> = None;
        for (rank, loaded_rank) in ranks.iter().zip(loaded.iter()) {
            let measured = measure_nvml(rank.device, "after_golden_full")?;
            let rank_diag = sanitizer_diagnostic_bytes(loaded_rank, &plan.full.buckets)?;
            if let Some(bytes) = measured {
                let peak_with_diag = bytes.saturating_add(rank_diag);
                if peak_with_diag > memory_limit {
                    local_over =
                        Some(local_over.map_or(peak_with_diag, |prev| prev.max(peak_with_diag)));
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
                reclaim_oversized_ranks(ranks.take(), loaded, &meta_caches, &base_model_runners);
                platform::reclaim::flush()
                    .context("flushing reclaimed sanitizer PoisonPool/runner allocations")?;
                remeasure_after_reclaim(
                    memory_limit,
                    &mut baselines,
                    &mut measured_open_overheads,
                    loaded,
                    &local_measured,
                    (selected_slots, prev_arena, &plan.all_buckets),
                )?;
                let next_avail =
                    agreed_avail_bytes(memory_limit, &baselines, &measured_open_overheads, peers)?;
                if let Some((next_rows, next_tokens)) = next_retry_caps(
                    spec,
                    loaded,
                    (&layout, shape, &plan),
                    (
                        prev_arena,
                        selected_non_arena,
                        next_avail,
                        prefer_verbatim,
                        already_retried_shape,
                    ),
                    peers,
                )? {
                    prev_attempt = Some((prev_rows, prev_tokens, prev_arena));
                    max_rows_cap = next_rows;
                    max_tokens_cap = next_tokens;
                    continue;
                }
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
        return Ok((ranks.take(), plan, full_elapsed));
    }
}

fn agreed_avail_bytes(
    memory_limit: u64,
    baselines: &[u64],
    measured_open_overheads: &[u64],
    peers: &Peers,
) -> Result<u64> {
    let min_avail_bytes = baselines
        .iter()
        .zip(measured_open_overheads)
        .map(|(&baseline, &overhead)| {
            memory_limit.saturating_sub(baseline.saturating_add(overhead))
        })
        .min()
        .unwrap_or(0);
    peers
        .agree(min_avail_bytes, |parts| {
            parts.into_iter().min().unwrap_or(0)
        })
        .map_err(|failure| anyhow!(failure.reason))
}

fn remeasure_after_reclaim(
    memory_limit: u64,
    baselines: &mut [u64],
    measured_open_overheads: &mut [u64],
    loaded: &[LoadedRank],
    local_measured: &[(DeviceId, Option<u64>)],
    (selected_slots, prev_arena, all_buckets): (u32, u64, &[Bucket]),
) -> Result<()> {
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
        let prev_region = sanitizer_region_bytes(rank, selected_slots, all_buckets).unwrap_or(0);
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
            available = memory_limit.saturating_sub(baseline_slot.saturating_add(*overhead_slot)),
            limit = memory_limit,
            "sanitizer reclaimed oversized PoisonPool/runner and measured exact post-driver-init baseline"
        );
    }
    Ok(())
}

/// Strictly descends `(rows, total_tokens, arena_bytes)`:
/// 1. First keep `(prev_rows, prev_tokens)` if a strictly smaller compact `PoisonPool` now fits;
/// 2. Else if `prefer_verbatim` and `prev_rows > 1`, narrow row count to `prev_rows - 1`;
/// 3. Else keep `prev_rows` with a strictly shorter real prefix window if one fits;
/// 4. Else drop row count to `prev_rows - 1` with untrimmed prefix budget.
fn next_retry_caps(
    spec: &SanitizerSpec,
    loaded: &[LoadedRank],
    (layout, shape, plan): (&CacheLayout, &ReplayShape, &CalibratedPlan),
    (prev_arena, selected_non_arena, next_agreed_avail, prefer_verbatim, already_retried_shape): (
        u64,
        u64,
        u64,
        bool,
        bool,
    ),
    peers: &Peers,
) -> Result<Option<(Option<usize>, Option<usize>)>> {
    let prev_rows = plan.batch.rows.len();
    let prev_tokens = plan.batch.total_tokens();
    let local_compact_fits = !already_retried_shape
        && next_agreed_avail
            .checked_sub(selected_non_arena)
            .is_some_and(|budget| {
                let unit = crate::storage::pool::layout::MAX_ALIGN;
                let aligned_budget = (budget / unit).saturating_mul(unit);
                let compact = build_poison_layout(layout, &plan.full.pages, Some(aligned_budget));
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
        return Ok(Some((Some(prev_rows), Some(prev_tokens))));
    }
    let next_cap = prev_rows.saturating_sub(1);
    if prefer_verbatim && next_cap >= 1 {
        return Ok(Some((Some(next_cap), None)));
    }
    if shorter_prefix_fits {
        return Ok(Some((Some(prev_rows), Some(prev_tokens - 1))));
    }
    if next_cap >= 1 {
        return Ok(Some((Some(next_cap), None)));
    }
    Ok(None)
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

fn retain_primary_contexts(
    launch: &proto::config::EngineArgs,
) -> Result<(Vec<platform::PrimaryContext>, Vec<DeviceId>)> {
    let mut contexts = Vec::with_capacity(launch.devices.len());
    let mut devices = Vec::with_capacity(launch.devices.len());
    for &ordinal in &launch.devices {
        let Ok(raw) = i32::try_from(ordinal) else {
            continue;
        };
        let device = DeviceId(raw);
        match platform::PrimaryContext::retain(device) {
            Ok(ctx) => {
                contexts.push(ctx);
                devices.push(device);
            }
            Err(err) if err.is_out_of_memory() => {
                tracing::info!(
                    %err,
                    "sanitizer CUDA primary context retain hit OOM before registration; \
                     deferring to rank load"
                );
            }
            Err(err) => {
                return Err(err).context("retaining sanitizer CUDA primary context");
            }
        }
    }
    Ok((contexts, devices))
}

/// Bounds the sanitizer's replay prefill micro-chunk size using the serving deployment's own
/// buckets and page size (zero magic numbers):
///
/// 1. Compute the natural decode-step token envelope `max(max_decode_tokens, page)` clamped to
///    `configured_chunk` (`scheduler.chunked_prefill_size` or `max_model_len`), so no single
///    replay prefill step monopolizes the GPU far beyond one serving decode step.
/// 2. Snap down to the largest serving prefill bucket `<= envelope` when one exists so every full
///    replay prefill chunk hits the serving selection table (`found == 1`, zero online GEMM
///    benchmarking) and keeps the sanitizer activation region compact inside `memory_limit`.
fn bounded_replay_prefill_chunk<'a>(
    serving_buckets: impl IntoIterator<Item = &'a Bucket>,
    page: u32,
    configured_chunk: u32,
) -> u32 {
    let mut max_decode_tokens = 0_u32;
    let mut prefill_tokens = Vec::new();
    for bucket in serving_buckets {
        if bucket.is_expert_join() || bucket.is_media() || bucket.mode.is_host() {
            continue;
        }
        if bucket.is_decode() {
            max_decode_tokens = max_decode_tokens.max(bucket.tokens);
        } else if bucket.tokens > 0 {
            prefill_tokens.push(bucket.tokens);
        }
    }
    let envelope = max_decode_tokens
        .max(page.max(1))
        .min(configured_chunk.max(1));
    prefill_tokens
        .into_iter()
        .filter(|&tokens| tokens <= envelope)
        .max()
        .unwrap_or(envelope)
        .max(1)
}

/// Pre-plans all `buckets` on each `GoldenRank` in parallel on a least-priority stream outside the
/// replay GPU step, passively waiting for idle GPUs via `TurnstileClient::wait_idle` before each
/// bucket's GPU plan kernels so non-MPS cubin loading and cuBLASLt `fastest()` benchmarking never
/// collide with active live serving. Skips gracefully when `memory_limit` leaves insufficient room
/// for the planning region or when the idle gate is revoked/timed out.
fn preplan_golden_ranks(
    ranks: &mut [GoldenRank],
    buckets: &[Bucket],
    memory_limit: u64,
    turnstile: Option<(&TurnstileClient, Duration)>,
) {
    if ranks.is_empty() || buckets.is_empty() {
        return;
    }
    let began = Instant::now();
    let rank_count = ranks.len();
    std::thread::scope(|scope| {
        let handles: Vec<_> = ranks
            .iter_mut()
            .enumerate()
            .map(|(index, rank)| {
                spawn_rank(scope, index, move || {
                    let graphs = Forward::graphs(&rank.runner);
                    let peak = graphs.planning_peak(buckets);
                    if peak == 0 {
                        return;
                    }
                    let Ok(granularity) = vmm_granularity(rank.device) else {
                        return;
                    };
                    let planning_bytes = (peak as usize)
                        .max(1)
                        .next_multiple_of(granularity.max(1))
                        as u64;
                    let current = rank
                        .client
                        .as_deref()
                        .and_then(|c| c.sanitizer_usage(rank.device).ok())
                        .or_else(|| measure_nvml(rank.device, "preplan_golden_check").ok().flatten())
                        .unwrap_or(0);
                    let needed = current.saturating_add(planning_bytes);
                    if needed > memory_limit {
                        tracing::info!(
                            rank = index,
                            device = rank.device.0,
                            current,
                            planning_bytes,
                            memory_limit,
                            "skipping sanitizer pre-plan: memory_limit too tight for planning region"
                        );
                        return;
                    }
                    if let Err(error) =
                        reserve_outside(rank.client.as_deref(), rank.device, needed, memory_limit)
                    {
                        tracing::info!(
                            rank = index,
                            device = rank.device.0,
                            error = %format!("{error:#}"),
                            "skipping sanitizer pre-plan: outside reservation declined"
                        );
                        return;
                    }
                    rank.watch.phase("pre-planning replay shapes");
                    let planning = match graphs.planning(buckets) {
                        Ok(planning) => planning,
                        Err(error) => {
                            tracing::info!(
                                rank = index,
                                device = rank.device.0,
                                error = %format!("{error:#}"),
                                "skipping sanitizer pre-plan: planning graphs failed"
                            );
                            let _ = reserve_outside(
                                rank.client.as_deref(),
                                rank.device,
                                current,
                                memory_limit,
                            );
                            return;
                        }
                    };
                    let capturer = match Runner::capturer(&rank.runner, planning) {
                        Ok(capturer) => capturer,
                        Err(error) => {
                            tracing::info!(
                                rank = index,
                                device = rank.device.0,
                                error = %format!("{error:#}"),
                                "skipping sanitizer pre-plan: capturer init failed"
                            );
                            let _ = reserve_outside(
                                rank.client.as_deref(),
                                rank.device,
                                current,
                                memory_limit,
                            );
                            return;
                        }
                    };
                    let ordered = rank_sharded_order(buckets, index, rank_count);
                    let mut planned_runs = 0u64;
                    for bucket in &ordered {
                        if let Some((client, timeout)) = turnstile
                            && let Err(error) = client.wait_idle(timeout)
                        {
                            tracing::info!(
                                rank = index,
                                device = rank.device.0,
                                %bucket,
                                error = %format!("{error:#}"),
                                "stopping sanitizer GoldenRef pre-plan: idle gate did not clear"
                            );
                            break;
                        }
                        match capturer
                            .graphs()
                            .plan(capturer.as_ref(), bucket, &rank.kernels)
                        {
                            Ok(cost) => {
                                planned_runs = planned_runs.saturating_add(cost.planned.runs);
                            }
                            Err(error) => {
                                tracing::info!(
                                    rank = index,
                                    device = rank.device.0,
                                    %bucket,
                                    error = %format!("{error:#}"),
                                    "sanitizer pre-plan skipped bucket"
                                );
                            }
                        }
                    }
                    tracing::info!(
                        rank = index,
                        device = rank.device.0,
                        buckets = ordered.len(),
                        planned_runs,
                        elapsed_ms = began.elapsed().as_millis() as u64,
                        "sanitizer completed pre-plan for GoldenRef buckets"
                    );
                })
            })
            .collect();
        for handle in handles.into_iter().flatten() {
            let _ = handle.join();
        }
    });
}

/// Pre-plans `buckets` for a staged candidate generation's kernels outside the replay GPU step,
/// passively waiting for idle GPUs via `TurnstileClient::wait_idle` before each bucket's GPU plan
/// kernels while strictly reusing each rank's already-allocated `PlanningRegion` (zero new GPU
/// memory allocation).
fn preplan_candidate_ranks(
    ranks: &mut [GoldenRank],
    candidates: &mut [Candidate],
    buckets: &[Bucket],
    turnstile: Option<(&TurnstileClient, Duration)>,
) {
    if ranks.is_empty() || candidates.is_empty() || buckets.is_empty() {
        return;
    }
    let began = Instant::now();
    let rank_count = ranks.len();
    std::thread::scope(|scope| {
        let handles: Vec<_> = ranks
            .iter_mut()
            .zip(candidates.iter_mut())
            .enumerate()
            .map(|(index, (rank, candidate))| {
                spawn_rank(scope, index, move || {
                    let runner = match &candidate.replacement {
                        Some((_, cand_runner, _, _)) => cand_runner,
                        None => &rank.runner,
                    };
                    let graphs = Forward::graphs(runner);
                    let peak = graphs.planning_peak(buckets);
                    // Only reuse an already-allocated `PlanningRegion` so candidate pre-plan
                    // allocates zero extra device memory against `memory_limit`.
                    if peak == 0 || graphs.planning_bytes() < peak {
                        return;
                    }
                    rank.watch.phase("pre-planning candidate shapes");
                    let Ok(planning) = graphs.planning(buckets) else {
                        return;
                    };
                    let Ok(capturer) = Runner::capturer(runner, planning) else {
                        return;
                    };
                    let ordered = rank_sharded_order(buckets, index, rank_count);
                    let mut planned_runs = 0u64;
                    for bucket in &ordered {
                        if let Some((client, timeout)) = turnstile
                            && let Err(error) = client.wait_idle(timeout)
                        {
                            tracing::info!(
                                rank = index,
                                device = rank.device.0,
                                %bucket,
                                error = %format!("{error:#}"),
                                "stopping sanitizer candidate pre-plan: idle gate did not clear"
                            );
                            break;
                        }
                        if let Ok(cost) =
                            capturer
                                .graphs()
                                .plan(capturer.as_ref(), bucket, &candidate.kernels)
                        {
                            planned_runs = planned_runs.saturating_add(cost.planned.runs);
                        }
                    }
                    tracing::info!(
                        rank = index,
                        device = rank.device.0,
                        buckets = ordered.len(),
                        planned_runs,
                        elapsed_ms = began.elapsed().as_millis() as u64,
                        "sanitizer completed pre-plan for candidate buckets"
                    );
                })
            })
            .collect();
        for handle in handles.into_iter().flatten() {
            let _ = handle.join();
        }
    });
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
    let page = model_runner.page_tokens();
    let configured_chunk = launch
        .engine_config
        .scheduler
        .chunked_prefill_size
        .map_or(launch.engine_config.model.max_model_len, |size| {
            size.get() as u32
        });
    let max_prefill_chunk =
        bounded_replay_prefill_chunk(model_runner.buckets().iter(), page, configured_chunk);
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
        max_prefill_chunk,
        vocabulary: 0,
        expert_union,
    };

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
        load_golden_modules(compiler, &mut loaded)?;
        Ok(loaded)
    } else {
        preload_open_key_modules(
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

    #[test]
    fn bounded_replay_prefill_chunk_aligns_to_serving_decode_envelope_and_configured_cap() {
        use crate::batch::StepMode;
        use crate::runner::buckets::Bucket;

        let serving = vec![
            Bucket::step("step", StepMode::DECODE_GREEDY, 16, 64),
            Bucket::step("step", StepMode::DECODE_GREEDY, 64, 256),
            Bucket::step("step", StepMode::PREFILL_GREEDY, 16, 16),
            Bucket::step("step", StepMode::PREFILL_GREEDY, 32, 32),
            Bucket::step("step", StepMode::PREFILL_GREEDY, 64, 64),
            Bucket::step("step", StepMode::PREFILL_GREEDY, 64, 128),
            Bucket::step("step", StepMode::PREFILL_GREEDY, 64, 256),
            Bucket::step("step", StepMode::PREFILL_GREEDY, 64, 512),
        ];

        // Speculative serving (decode max = 256, page = 64, chunked_prefill = 2048 or max_model_len):
        // snaps to serving prefill bucket 256 instead of running 2,028 tokens in one step.
        assert_eq!(
            super::bounded_replay_prefill_chunk(&serving, 64, 262_144),
            256
        );
        assert_eq!(super::bounded_replay_prefill_chunk(&serving, 64, 2048), 256);
        // Smaller explicit `chunked_prefill_size` is always honored.
        assert_eq!(super::bounded_replay_prefill_chunk(&serving, 64, 128), 128);
        assert_eq!(super::bounded_replay_prefill_chunk(&serving, 64, 96), 64);

        // Non-speculative serving (decode max = 64, page = 64): snaps to 64.
        let non_spec = vec![
            Bucket::step("step", StepMode::DECODE_GREEDY, 64, 64),
            Bucket::step("step", StepMode::PREFILL_GREEDY, 64, 64),
            Bucket::step("step", StepMode::PREFILL_GREEDY, 64, 512),
        ];
        assert_eq!(super::bounded_replay_prefill_chunk(&non_spec, 64, 4096), 64);

        // Fallback when no serving prefill bucket <= envelope: clamps cleanly to envelope.
        let only_large = vec![
            Bucket::step("step", StepMode::DECODE_GREEDY, 16, 32),
            Bucket::step("step", StepMode::PREFILL_GREEDY, 64, 512),
        ];
        assert_eq!(
            super::bounded_replay_prefill_chunk(&only_large, 64, 4096),
            64
        );

        // Verify `CalibratedPlan::build` with bounded `max_prefill_chunk = 256` splits a 4-row x
        // 507-token (2,028-token) batch into compact <=256-token replay buckets while
        // preserving scored-step structure across both full and halved plans.
        let chunk = super::bounded_replay_prefill_chunk(&serving, 64, 262_144);
        let shape = super::ReplayShape {
            max_model_len: 4096,
            prefill: std::borrow::Cow::Borrowed("step"),
            decode: std::borrow::Cow::Borrowed("step"),
            decode_rows: 64,
            drafts: 3,
            max_prefill_chunk: chunk,
            vocabulary: 32,
            expert_union: false,
        };
        let batch = crate::process::sanitizer::replay::ReplayBatch {
            seq: 1,
            rows: (0..4)
                .map(|row| crate::process::sanitizer::replay::ReplayRow {
                    request_id: row + 1,
                    prefix_tokens: (0..503).map(|t| ((row as u32 + t) % 29) + 1).collect(),
                    step_tokens: vec![1, 2, 3, 4],
                    followup_tokens: vec![5, 6, 7, 8, 9, 10, 11, 12],
                    kind: crate::process::sanitizer::replay::ReplayKind::Decode,
                    seed: None,
                    has_multimodal: false,
                })
                .collect(),
        };
        let plan =
            super::CalibratedPlan::build(&batch, &shape, 64).expect("bounded replay plan builds");
        assert!(
            plan.all_buckets.iter().all(|b| b.tokens <= chunk),
            "every replay bucket must stay within bounded max_prefill_chunk={chunk}, got {:?}",
            plan.all_buckets
                .iter()
                .map(|b| b.tokens)
                .collect::<Vec<_>>()
        );
        assert!(plan.full.scored_step_count() >= 1);
    }
}

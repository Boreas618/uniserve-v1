//! Sanitizer worker [`Session`]: pinned Gen 0 `GoldenRef` loading, NVML-bounded `PoisonPool`
//! sizing with reclaim-and-retry, candidate verification orchestration, and orderly teardown.

use std::borrow::Cow;
use std::collections::BTreeSet;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Context as _, Result, anyhow, bail};
use platform::{Background, DeviceId};
use proto::config::GraphOptions;

use crate::process::topology::ranks::{Backing, LoadedRank, ModelRunner, load_ranks};
use crate::process::updates::generation::same_modules;
use crate::runner::buckets::{Bucket, Buckets};

use super::super::group::Peers;
use super::super::numeric_gate::{CalibrationBaseline, GateMetrics, GateTally, Verdict, agreement};
use super::super::poison::{PoisonTampering, build_poison_layout};
use super::super::progress::Progress;
use super::super::published::{
    Identity, Publisher, Speculation, build_digest_of, checkpoint_of, config_digest_of, format_of,
    kernel_digest_of, options_digest_of, weights_digest_of,
};
use super::super::replay::{
    BatchLimits, CalibratedPlan, ReplayBatch, ReplayShape, SuiteOutputs, batch_digest,
    candidate_buckets, select_fitting_batch,
};
use super::super::{SanitizerRunConfig, VerifyOutcome};
use super::candidate::{
    Build, Candidate, StagedCandidate, build_remodeled_candidates, build_replaced_candidates,
    compare_operators_offline, golden_kernel_entries, judged, release_candidates,
    same_model_options,
};
use super::memory::{settle_sanitizer_devices, settle_sanitizer_outside};
use super::modules::{discover_open_keys, load_golden_modules, preload_open_key_modules};
use super::rank::{
    GoldenRank, TeardownMode, init_golden_ranks, open_sanitizer_ranks, teardown_mode_for_exit,
    teardown_ranks,
};
use super::replay::{ReplayRun, evaluate_candidate_tally, run_replay_suites};
use super::{Built, Failure, meeting};

/// Sanitizer worker session holding pinned Gen 0 `GoldenRef`, the active real [`CalibratedPlan`]
/// of the pinned batch and the matched-sample [`CalibrationBaseline`]. Every byte it holds on a
/// GPU is reserved at its exact size in Storage Server `DeviceStorage` and admitted against the
/// GPU's room (`DeviceBound`).
pub(super) struct Session<'a> {
    /// The capability of the sanitizer thread that owns the session: its ranks' storage, modules
    /// and communicators are made and released on that thread or on scoped threads it starts,
    /// including when the session drops without an explicit teardown.
    pub(super) background: &'a Background,
    pub(super) compiler: Arc<crate::modules::kernels::Compiler>,
    pub(super) ranks: Vec<GoldenRank>,
    /// Every real batch the session was started with: the pinned batch is a form of one of them,
    /// and self-calibration also replays the others that the ranks' memory holds.
    pub(super) batches: Vec<ReplayBatch>,
    /// Token budget of the batches one calibration replays (`sanitizer_config.replay_tokens`).
    pub(super) replay_tokens: usize,
    /// Maximum GPU duty-cycle fraction while overlapping live serving
    /// (`sanitizer_config.gpu_budget_fraction`).
    pub(super) gpu_budget_fraction: f64,
    pub(super) plan: CalibratedPlan,
    pub(super) shape: ReplayShape,
    pub(super) page: u32,
    pub(super) calibration: CalibrationBaseline,
    pub(super) calibrated: bool,
    pub(super) staged: Option<StagedCandidate>,
    pub(super) identity: Identity,
    /// The pinned Gen 0 `GoldenRef` graph options as the sanitizer judges them ([`judged`]): the
    /// options the epoch's own model runs under when it replays another epoch's steps.
    pub(super) golden: GraphOptions,
    pub(super) publisher: Publisher,
    pub(super) golden_full_elapsed: Duration,
    /// `(kernel_digest, options_digest)` pairs already verified in this epoch (Gen 0 plus every
    /// admitted candidate generation) for cryptographic isomorphic skip-reverification.
    pub(super) verified_fingerprints: BTreeSet<([u8; 32], [u8; 32])>,
    /// Whether this session spans multiple hosts (`Peers::spans_hosts()`), so implicit `Drop`
    /// unwinds abort communicators locally instead of entering collective `ncclCommDestroy`.
    pub(super) spans_hosts: bool,
}

impl<'a> Session<'a> {
    /// Loads pinned Gen 0 `GoldenRef` over zero-copy RO shared weights and builds the real
    /// [`CalibratedPlan`] + `PoisonPool` arena, each byte reserved at its exact size.
    pub(super) fn load(
        background: &'a Background,
        spec: &mut SanitizerRunConfig,
        progress: &Progress,
        peers: &Peers,
    ) -> Result<Self> {
        peers
            .check_cancelled()
            .map_err(|failure| anyhow!(failure.reason))?;
        if spec.batches.is_empty() {
            bail!(
                "sanitizer started with zero real ReplayBuffer batches (synthetic fallback is \
                 prohibited)"
            );
        }

        let launch = prepare_golden_launch(spec);

        crate::modules::kernels::serve(&launch)?;
        let (_preloaded_contexts, preloaded_devices) = retain_primary_contexts(&launch)?;

        let compiler = match crate::modules::kernels::share_compiler_in_scope() {
            Some(compiler) => compiler,
            None => {
                let pre_resolved_env = spec.pre_resolved_env.clone();
                let environment = if pre_resolved_env.is_some() {
                    None
                } else {
                    Some(
                        crate::modules::kernels::Syncing::spawn(
                            launch.engine_config.builder.clone(),
                        )
                        .context("spawning the sanitizer builder environment's sync")?,
                    )
                };
                crate::modules::kernels::start(&launch, false, || match pre_resolved_env {
                    Some((env, mut toolchain)) => {
                        toolchain.rebuild_identities();
                        Ok((env, toolchain))
                    }
                    None => match environment {
                        Some(syncing) => syncing.wait(),
                        None => crate::modules::kernels::environment(&launch.engine_config.builder),
                    },
                })?
                .context("the sanitizer computes on devices and compiles their modules")?
            }
        };

        peers
            .check_cancelled()
            .map_err(|failure| anyhow!(failure.reason))?;
        let model_runner = ModelRunner::of(&launch, None)?;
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

        let mut loaded = load_golden_ranks(
            background,
            spec,
            &launch,
            &compiler,
            model_runners,
            &preloaded_devices,
            peers,
        )?;
        let loaded_devices: Vec<DeviceId> = loaded
            .iter()
            .filter_map(|rank| rank.model_runner.device())
            .collect();
        settle_sanitizer_devices(background, &loaded_devices)?;

        let baselines = measure_post_warmup_baselines(&loaded)?;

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

        let (ranks, plan, golden_full_elapsed) = size_and_warm_golden(
            background,
            spec,
            baselines,
            &mut loaded,
            (&shape, page),
            progress,
            peers,
        )?;

        let local_kernel_entries = golden_kernel_entries(&ranks);
        let agreed_kernel_entries = peers
            .agree(local_kernel_entries, |parts| {
                parts.into_iter().flatten().collect::<BTreeSet<String>>()
            })
            .map_err(|failure| anyhow!(failure.reason))?;
        let kernel_digest = kernel_digest_of(&agreed_kernel_entries);
        let options_digest = options_digest_of(&judged(&spec.golden));

        let config = &launch.engine_config;
        let identity = Identity {
            checkpoint: checkpoint_of(config),
            format: format_of(config),
            batch_digest: batch_digest(&plan.batch),
            layout: super::super::published::layout(config),
            weights_digest: weights_digest_of(config),
            config_digest: config_digest_of(config),
            build_digest: build_digest_of(compiler.build()),
            kernel_digest,
            options_digest,
            speculative: Some(Speculation::of(&judged(&spec.golden))),
        };
        let mut verified_fingerprints = BTreeSet::new();
        if kernel_digest != [0; 32] && options_digest != [0; 32] {
            verified_fingerprints.insert((kernel_digest, options_digest));
        }

        Ok(Self {
            background,
            compiler,
            ranks,
            batches: spec.batches.clone(),
            replay_tokens: spec.replay_tokens,
            gpu_budget_fraction: spec.launch.engine_config.sanitizer.gpu_budget_fraction,
            plan,
            shape,
            page,
            calibration: CalibrationBaseline::default(),
            calibrated: false,
            staged: None,
            identity,
            golden: judged(&spec.golden),
            publisher,
            golden_full_elapsed,
            verified_fingerprints,
            spans_hosts: peers.spans_hosts(),
        })
    }

    /// Re-measures and settles each sanitizer rank's exact driver-owned NVML bytes (e.g. cuBLASLt
    /// handles/workspaces lazily created on a forward) into `Item::Sanitizer` in parallel across
    /// devices.
    pub(super) fn settle_sanitizer_memory(&self) -> Result<()> {
        let background = self.background;
        let devices: Vec<DeviceId> = self.ranks.iter().map(|rank| rank.device).collect();
        settle_sanitizer_devices(background, &devices)
    }

    /// Verifies candidate generation `generation` (`stated`) directly against pinned Gen 0
    /// `GoldenRef` (`golden`) using `PoisonPool` (`0x7FC0_0000`) and matched-sample `B/2`
    /// self-calibrated [`evaluate_gate`].
    ///
    /// When the candidate resolves to a `(kernel_digest, options_digest)` already verified in this
    /// epoch (cryptographically identical weights, layout, kernels, and numerical options), skips
    /// redundant GPU replay while still preserving full `NumericGate` verification on every actual
    /// kernel/option change. Per-operator `compare_operators` runs ONLY offline after a refusal.
    pub(super) fn verify(
        &mut self,
        generation: u64,
        (stated, golden): (&GraphOptions, &GraphOptions),
        tolerance: f64,
        peers: &Peers,
        on_executing: impl FnOnce() -> Result<()>,
    ) -> std::result::Result<VerifyOutcome, Failure> {
        let background = self.background;
        peers.check_cancelled()?;
        let verify_began = Instant::now();
        let (stated, golden) = (&judged(stated), &judged(golden));
        let cancel = peers.cancel_signal();
        let built = self.build(generation, (stated, golden), peers);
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
            (built, Err(unbuilt)) => {
                if let Ok(build) = built {
                    self.give_back(build.candidates)?;
                }
                return Err(Failure {
                    reason: unbuilt.reason,
                    poisoned: unbuilt.poisoned,
                    agreed: true,
                    cancelled: cancel.is_cancelled(),
                });
            }
            (Err(failure), Ok(_)) => return Err(failure),
        };

        // Compute canonical candidate fingerprint across all ranks and hosts for isomorphic
        // skip-reverification (weights/format/layout are invariant within one epoch).
        let local_cand_entries: BTreeSet<String> = build
            .candidates
            .iter()
            .flat_map(|c| c.kernel_entries.iter().cloned())
            .collect();
        let agreed_cand_entries = peers.agree(local_cand_entries, |parts| {
            parts.into_iter().flatten().collect::<BTreeSet<String>>()
        })?;
        let cand_kernel_digest = kernel_digest_of(&agreed_cand_entries);
        let cand_options_digest = options_digest_of(stated);
        let local_isomorphic = is_isomorphic_candidate(
            cand_kernel_digest,
            cand_options_digest,
            self.identity.kernel_digest,
            build.same_golden_modules,
            &self.verified_fingerprints,
        );
        let isomorphic = peers.agree(local_isomorphic, |parts| parts.into_iter().all(|v| v))?;
        if isomorphic {
            if cand_kernel_digest != [0; 32] && cand_options_digest != [0; 32] {
                self.verified_fingerprints
                    .insert((cand_kernel_digest, cand_options_digest));
            }
            self.give_back(build.candidates)?;
            self.publish(peers)?;
            let local_base = self
                .ranks
                .iter()
                .find_map(|rank| rank.golden_outputs.as_ref())
                .map(|suite| agreement(std::iter::once(suite)));
            let (baseline_chosen, baseline_candidates) = peers.agree(local_base, |parts| {
                parts.into_iter().flatten().next().unwrap_or_default()
            })?;
            tracing::info!(
                generation,
                build_ms,
                "sanitizer skipped redundant GPU replay for isomorphic candidate generation"
            );
            return Ok(VerifyOutcome {
                metrics: GateMetrics::default(),
                operator: None,
                verdict: Verdict::Admitted,
                chosen: baseline_chosen.clone(),
                candidates: baseline_candidates.clone(),
                baseline_chosen,
                baseline_candidates,
                forward_ms: 0,
                opens: decided.opens,
            });
        }

        on_executing()
            .map_err(|error| Failure::poisoned(format!("telling the engine: {error:#}")))?;
        let began = Instant::now();
        self.staged = Some(StagedCandidate {
            generation,
            candidates: build.candidates,
            outputs: Vec::new(),
            worst: None,
        });

        let (metrics, verdict) = self.compare_staged(tolerance, peers)?;
        if matches!(verdict, Verdict::Admitted)
            && cand_kernel_digest != [0; 32]
            && cand_options_digest != [0; 32]
        {
            self.verified_fingerprints
                .insert((cand_kernel_digest, cand_options_digest));
        }

        // Demoted per-operator diagnostic: runs ONLY offline after a NumericGate refusal (and
        // never when admitted, so cross-operator fusions like Qwen3.6 `route_lin` pass naturally).
        let operator_began = Instant::now();
        let operator = if matches!(verdict, Verdict::Refused(_))
            && metrics.poison_tampered_bytes == 0
            && decided.changed
        {
            if let Some(mut staged) = self.staged.take() {
                let diag = compare_operators_offline(
                    background,
                    &mut self.ranks,
                    &self.compiler,
                    &self.plan.full,
                    &mut staged,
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
        self.settle_sanitizer_memory()
            .map_err(|error| Failure::clean(format!("{error:#}")))?;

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

    /// Builds the candidate of `generation` on every local rank. The candidate's own storage
    /// (its modules, its model's derived storage, its activation region when it outgrows the
    /// Gen 0 one) is reserved at its exact size beside the replay content; a reservation the
    /// Storage Server refuses fails the build with the bytes asked and what the GPU lacked.
    fn build(
        &mut self,
        generation: u64,
        stated_golden: (&GraphOptions, &GraphOptions),
        peers: &Peers,
    ) -> std::result::Result<Build, Failure> {
        self.discard_staged()?;
        self.build_candidates(generation, stated_golden, peers)
    }

    fn build_candidates(
        &mut self,
        generation: u64,
        (stated, golden): (&GraphOptions, &GraphOptions),
        peers: &Peers,
    ) -> std::result::Result<Build, Failure> {
        let background = self.background;
        let sources = Arc::new(
            crate::modules::sources(&stated.builtins, stated.package.as_deref(), None)
                .map_err(|error| Failure::clean(format!("reading kernel sources: {error}")))?,
        );
        let kernels_only = same_model_options(stated, golden)
            && same_modules(stated, golden)
                .map_err(|error| Failure::clean(format!("comparing modules: {error:#}")))?;

        let candidates = match kernels_only {
            true => build_replaced_candidates(
                background,
                &mut self.ranks,
                &self.compiler,
                generation,
                &sources,
                peers,
            )?,
            false => build_remodeled_candidates(
                background,
                &mut self.ranks,
                &self.compiler,
                (&self.plan.full.buckets, None),
                (generation, &sources, stated),
                peers,
            )?,
        };
        Ok(Build {
            candidates,
            same_golden_modules: kernels_only,
        })
    }

    fn give_back(&self, candidates: Vec<Candidate>) -> std::result::Result<(), Failure> {
        let background = self.background;
        release_candidates(
            background,
            &self.ranks,
            &self.compiler,
            candidates,
            true,
            "release_candidate_activation_region",
        )
    }

    fn discard_staged(&mut self) -> std::result::Result<(), Failure> {
        let background = self.background;
        if let Some(staged) = self.staged.take() {
            release_candidates(
                background,
                &self.ranks,
                &self.compiler,
                staged.candidates,
                false,
                "discard_staged_activation_region",
            )?;
        }
        Ok(())
    }

    fn compare_staged(
        &mut self,
        tolerance: f64,
        peers: &Peers,
    ) -> std::result::Result<(GateMetrics, Verdict), Failure> {
        let background = self.background;
        let Some(mut staged) = self.staged.take() else {
            return Err(Failure::clean("no candidate is staged"));
        };
        let suite_began = Instant::now();
        let results = run_replay_suites(
            background,
            &mut self.ranks,
            Some(&mut staged.candidates),
            &self.plan.full,
            None,
            ReplayRun {
                phase: "candidate_full",
                verify_poison: true,
                gpu_budget_fraction: self.gpu_budget_fraction,
            },
            peers,
        )
        .map_err(|error| {
            if peers.cancel_signal().is_cancelled() {
                Failure::cancelled(format!("{error:#}"))
            } else {
                Failure::poisoned(format!("{error:#}"))
            }
        });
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

        let mut calibration_ms = 0_u64;
        let (metrics, verdict, calibration_ran) =
            match evaluate_candidate_tally(agreed_tally, tolerance, || {
                let elapsed = self.ensure_calibrated(peers)?;
                calibration_ms = elapsed.as_millis() as u64;
                Ok(self.calibration)
            }) {
                Ok(outcome) => outcome,
                Err(failure) => {
                    self.staged = Some(staged);
                    return Err(failure);
                }
            };
        tracing::info!(
            generation = staged.generation,
            suite_ms,
            tally_ms,
            calibration_ms,
            calibration_skipped = !calibration_ran,
            rows = metrics.rows,
            expected_rows = metrics.expected_rows,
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
        Ok((metrics, verdict))
    }

    /// Performs in-process teardown of every rank's sanitizer GPU resources inside the sanitizer's
    /// isolated [`platform::StreamScope`] and [`platform::private::PrivateScope`] without touching
    /// live serving's primary contexts, streams, or VMM pools.
    ///
    /// - [`TeardownMode::Orderly`]: collective `ncclCommDestroy` + scoped quiesce + VMM flush.
    /// - [`TeardownMode::AbortCollective`]: non-collective `ncclCommAbort` (never hangs waiting on
    ///   a cancelled, stuck, or lost peer host) + scoped quiesce + VMM flush on healthy local GPUs.
    /// - [`TeardownMode::Faulted`]: non-collective `ncclCommAbort`, skips quiesce/flush on a
    ///   sticky-faulted GPU context, and retires outside-quota ledger reservations cleanly.
    pub(super) fn teardown(mut self, mode: TeardownMode) {
        let background = self.background;
        let began = Instant::now();
        let devices: Vec<DeviceId> = self.ranks.iter().map(|rank| rank.device).collect();
        let _ = self.discard_staged();
        let ranks = std::mem::take(&mut self.ranks);
        let private_guards = teardown_ranks(background, ranks, mode);

        let _ = self.compiler.release_unused_images();
        let _ = crate::modules::release_unused_modules();
        if mode.reclaims_local_gpu() {
            // Quiesce ONLY the sanitizer's isolated `StreamScope` and flush deferred VMM unmaps;
            // never call `reclaim::begin_discard()` or `PrimaryContext::reset_all()` in-process!
            for &device in &devices {
                if let Err(error) = platform::quiesce(background, device) {
                    tracing::warn!(
                        device = device.0,
                        %error,
                        "sanitizer scoped stream quiesce failed during teardown"
                    );
                }
            }
            if let Err(error) = platform::reclaim::flush(background) {
                tracing::warn!(%error, "sanitizer reclaim flush failed during orderly teardown");
            }
            if let Some(scope) = platform::private::current_scope() {
                for device in devices {
                    scope.reset_driver_bytes(device);
                }
            }
        }
        // Detach isolated `PrivateScope` accounting hooks LAST, after every GPU resource, stream
        // quiesce, and deferred VMM unmap flush has completed.
        for guard in private_guards {
            guard.retire(background);
        }
        tracing::info!(
            poisoned = !mode.reclaims_local_gpu(),
            ?mode,
            elapsed_ms = began.elapsed().as_millis() as u64,
            "in-process sanitizer completed orderly teardown"
        );
    }
}

impl Drop for Session<'_> {
    fn drop(&mut self) {
        // If `Session` unwinds without an explicit `Session::teardown` call (e.g. a broken IPC
        // send), drop any staged candidate runners first so cloned transport region leases clear
        // before tearing down the golden ranks' expert-exchange transports in parallel. On a
        // multi-host session, implicit drop never completed a cluster-wide `Shutdown` handshake,
        // so it must abort communicators locally (`AbortCollective`) rather than hanging in
        // collective `ncclCommDestroy`.
        let background = self.background;
        let mode = teardown_mode_for_exit(self.spans_hosts, false, false);
        self.staged = None;
        let ranks = std::mem::take(&mut self.ranks);
        if !ranks.is_empty() {
            let devices: Vec<DeviceId> = ranks.iter().map(|rank| rank.device).collect();
            let private_guards = teardown_ranks(background, ranks, mode);
            for device in devices {
                let _ = platform::quiesce(background, device);
            }
            let _ = platform::reclaim::flush(background);
            for guard in private_guards {
                guard.retire(background);
            }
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

/// Selects the sanitizer's replay content, opens ranks over it, and runs the Gen 0 `golden_full`
/// pass.
///
/// The content is the widest form of the real batches within `sanitizer_config.replay_tokens`
/// ([`select_fitting_batch`]): no device memory budget narrows it. Every byte it takes is
/// reserved at its exact size as the ranks open (the `PoisonPool` arena, KV structures, slot
/// buffers and activation region, from their exact allocation sizes) and the growth the first
/// forward leaves (driver handles and workspaces, measured) is booked once the pass ended. The
/// Storage Server admits each reservation against the GPU's room, reclaiming from older epochs of
/// the deployment when the room is short; one it refuses fails the session with the bytes asked
/// and what the GPU lacked.
fn size_and_warm_golden(
    background: &Background,
    spec: &SanitizerRunConfig,
    baselines: Vec<u64>,
    loaded: &mut [LoadedRank],
    (shape, page): (&ReplayShape, u32),
    progress: &Progress,
    peers: &Peers,
) -> Result<(Vec<GoldenRank>, CalibratedPlan, Duration)> {
    let cancel = peers.cancel_signal();
    peers
        .check_cancelled()
        .map_err(|failure| anyhow!(failure.reason))?;
    // When comparing against a predecessor epoch's published `GoldenRef`, prefer narrowing
    // verbatim row counts (`0..k`, matching `is_verbatim_row_prefix`) over prefix trimming,
    // which alters prompt tokens and forces `Uncompared("rebuilding GoldenRef")`.
    let prefer_verbatim = crate::process::topology::ranks::beside(&spec.launch).is_some();
    let layout = Arc::clone(service::lock(&loaded[0].text()?.cache).layout());
    let selected_batch = select_fitting_batch(
        &spec.batches,
        shape,
        page,
        BatchLimits {
            max_replay_tokens: spec.replay_tokens,
            prefer_verbatim,
        },
    )
    .ok_or_else(|| {
        anyhow!(
            "no real ReplayBuffer batch has a row the sanitizer replays within \
             sanitizer_config.replay_tokens ({}) and the replay shapes the deployment serves",
            spec.replay_tokens
        )
    })?;
    let plan = CalibratedPlan::build(&selected_batch, shape, page)?;
    let selected_slots = plan.full.slots + 1;
    let poison_layout = build_poison_layout(&layout, &plan.full.pages);
    let memories = open_sanitizer_ranks(
        background,
        loaded,
        (selected_slots, poison_layout.total_bytes),
        &plan.all_buckets,
        &baselines,
        cancel,
    )?;

    // The content digest the published reference names this batch by, in hexadecimal: two
    // sessions replayed the same real rows exactly when their digests are equal, whichever
    // requests and sequence numbers carried the rows.
    let digest: String = batch_digest(&plan.batch)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect();
    tracing::info!(
        batch_seq = plan.batch.seq,
        batch_digest = %digest,
        rows = plan.batch.rows.len(),
        total_tokens = plan.batch.total_tokens(),
        full_steps = plan.full.steps.len(),
        scored_steps = plan.full.scored_step_count(),
        bisections = plan.bisections.len(),
        poison_total_bytes = poison_layout.total_bytes,
        bystander_guards = poison_layout.bystander_ranges.len(),
        "sanitizer configured CalibratedPlan and PoisonPool from real ReplayBuffer batch"
    );

    let watches = loaded
        .iter()
        .map(|rank| progress.watch(rank.model_runner.rank() as usize))
        .collect();
    let abort_mode = teardown_mode_for_exit(peers.spans_hosts(), false, false);
    let mut ranks = TeardownGuard::new(
        init_golden_ranks(background, loaded, memories, watches, &plan.full.pages)?,
        move |ranks| {
            let devices: Vec<DeviceId> = ranks.iter().map(|rank| rank.device).collect();
            let private_guards = teardown_ranks(background, ranks, abort_mode);
            for device in devices {
                let _ = platform::quiesce(background, device);
            }
            let _ = platform::reclaim::flush(background);
            for guard in private_guards {
                guard.retire(background);
            }
        },
    );

    // Execute `golden_full` (graphed on decode/repeated buckets over least-priority full-SM
    // primary-context streams) to warm first-launch driver handles and check bystander
    // `PoisonPool` integrity on the Gen 0 baseline.
    let full_began = Instant::now();
    let full_outputs = run_replay_suites(
        background,
        &mut ranks,
        None,
        &plan.full,
        None,
        ReplayRun {
            phase: "golden_full",
            verify_poison: true,
            gpu_budget_fraction: spec.launch.engine_config.sanitizer.gpu_budget_fraction,
        },
        peers,
    )?;
    let full_elapsed = full_began.elapsed();

    // What the first forward left on each GPU (driver handles and workspaces) is measured and
    // booked at its exact size.
    let devices: Vec<DeviceId> = ranks.iter().map(|rank| rank.device).collect();
    settle_sanitizer_devices(background, &devices)?;
    for rank in ranks.iter() {
        settle_sanitizer_outside(rank.client.as_deref(), rank.device, "after_golden_full")?;
    }
    for (rank, (outputs, poison)) in ranks.iter_mut().zip(full_outputs) {
        rank.golden_outputs = outputs;
        rank.golden_poison = poison;
    }
    Ok((ranks.take(), plan, full_elapsed))
}

fn prepare_golden_launch(spec: &SanitizerRunConfig) -> proto::config::EngineArgs {
    let golden = judged(&spec.golden);
    let mut launch = spec.launch.clone();
    let config = &mut launch.engine_config;
    config.cuda_graph.clone_from(&golden.cuda_graph);
    config.max_logprobs = golden.max_logprobs;
    config.speculative.num_speculative_tokens = Some(golden.num_speculative_tokens);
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
///    benchmarking) and keeps the sanitizer activation region compact.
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

/// Resolves `(prefill, decode)` model step function names from a deployment's planned `buckets`
/// (ignoring `expert_join` buckets).
pub(super) fn replay_step_functions(buckets: &Buckets) -> (Cow<'static, str>, Cow<'static, str>) {
    let function = |decode: bool| -> Cow<'static, str> {
        buckets
            .iter()
            .find(|bucket| bucket.is_decode() == decode && !bucket.is_expert_join())
            .map_or(
                Cow::Borrowed(if decode { "decode" } else { "prefill" }),
                |bucket| bucket.function.clone(),
            )
    };
    (function(false), function(true))
}

fn build_shape_and_buckets(
    spec: &SanitizerRunConfig,
    model_runner: &ModelRunner,
    launch: &proto::config::EngineArgs,
    expert_union: bool,
) -> Result<(ReplayShape, u32, Buckets, u32)> {
    let (prefill, decode) = replay_step_functions(model_runner.buckets());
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
    let mut serving_buckets: Vec<Bucket> = model_runner
        .buckets()
        .iter()
        .filter(|bucket| {
            !bucket.is_expert_join()
                && !bucket.is_media()
                && !bucket.mode.is_host()
                && bucket.microbatches == 1
        })
        .cloned()
        .collect();
    serving_buckets.sort_by_key(|bucket| (bucket.tokens, bucket.rows, bucket.capacity));
    let shape_draft = ReplayShape {
        max_model_len: launch.engine_config.model.max_model_len,
        prefill,
        decode,
        decode_rows: model_runner
            .buckets()
            .iter()
            .filter(|bucket| bucket.is_decode() && !bucket.is_expert_join())
            .map(|bucket| bucket.rows)
            .max()
            .unwrap_or(1),
        drafts: launch.engine_config.speculative.num_speculative_tokens(),
        max_prefill_chunk,
        vocabulary: 0,
        expert_union,
        serving_buckets,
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
    background: &Background,
    spec: &mut SanitizerRunConfig,
    launch: &proto::config::EngineArgs,
    compiler: &crate::modules::kernels::Compiler,
    model_runners: Vec<ModelRunner>,
    preloaded_devices: &[DeviceId],
    peers: &Peers,
) -> Result<Vec<LoadedRank>> {
    let open_keys = discover_open_keys(background, &model_runners);
    let rank_meeting = meeting(spec)?;
    let all_empty = peers
        .agree(
            open_keys.as_ref().is_some_and(BTreeSet::is_empty),
            |parts| parts.into_iter().all(|empty| empty),
        )
        .map_err(|failure| anyhow!(failure.reason))?;
    if all_empty {
        let mut loaded = load_ranks(
            background,
            model_runners,
            Backing::Sanitizer {
                storage: &spec.storage,
                compiler: None,
                engine_id: super::super::SANITIZER_ENGINE_ID,
                room: spec.room.as_ref(),
            },
            launch,
            rank_meeting,
        )?;
        load_golden_modules(background, compiler, &mut loaded, peers)?;
        Ok(loaded)
    } else {
        preload_open_key_modules(
            background,
            compiler,
            &model_runners,
            launch,
            preloaded_devices,
            open_keys,
            peers,
        )?;
        let loaded = load_ranks(
            background,
            model_runners,
            Backing::Sanitizer {
                storage: &spec.storage,
                compiler: Some(compiler),
                engine_id: super::super::SANITIZER_ENGINE_ID,
                room: spec.room.as_ref(),
            },
            launch,
            rank_meeting,
        )?;
        // Drop any pre-loaded image not retained by `Backing::Sanitizer`'s `rank.kernels`
        // before measuring exact post-warmup baseline and sizing `PoisonPool`.
        let _ = compiler.release_unused_images();
        Ok(loaded)
    }
}

fn measure_post_warmup_baselines(loaded: &[LoadedRank]) -> Result<Vec<u64>> {
    let mut baselines: Vec<u64> = Vec::with_capacity(loaded.len());
    for rank in loaded {
        let device = rank
            .model_runner
            .device()
            .context("a sanitizer rank serves no device")?;
        let measured = settle_sanitizer_outside(rank.client.as_deref(), device, "load_golden_ref")?;
        baselines.push(measured.unwrap_or(0));
        tracing::info!(
            device = device.0,
            post_warmup_bytes = ?measured,
            "sanitizer measured and booked what loading the Gen 0 reference holds"
        );
    }
    Ok(baselines)
}

/// Returns `true` when a candidate generation is cryptographically isomorphic to an already
/// verified generation in this epoch:
/// - either its non-zero `(cand_kernel_digest, cand_options_digest)` matches an entry in
///   `verified_fingerprints`,
/// - or it compiled the exact same Wasm module sections and numerical model options as pinned
///   Gen 0 `GoldenRef` (`same_golden_modules == true`) and resolves to the exact same non-zero
///   compiled GPU kernel/launch digest (`cand_kernel_digest == golden_kernel_digest`), even when
///   non-semantic manifest changes (such as `[package.metadata.evoserve]` formatting in
///   `Cargo.toml`) changed the raw `Package::digest` inside `options_digest_of`.
fn is_isomorphic_candidate(
    cand_kernel_digest: [u8; 32],
    cand_options_digest: [u8; 32],
    golden_kernel_digest: [u8; 32],
    same_golden_modules: bool,
    verified_fingerprints: &BTreeSet<([u8; 32], [u8; 32])>,
) -> bool {
    if cand_kernel_digest == [0; 32] {
        return false;
    }
    if cand_options_digest != [0; 32]
        && verified_fingerprints.contains(&(cand_kernel_digest, cand_options_digest))
    {
        return true;
    }
    same_golden_modules
        && golden_kernel_digest != [0; 32]
        && cand_kernel_digest == golden_kernel_digest
}

#[cfg(test)]
mod tests {
    use std::sync::Barrier;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::super::rank::run_rank_tasks;
    use super::TeardownGuard;

    #[test]
    fn teardown_guard_runs_parallel_collective_release_on_error_and_skips_when_taken() {
        platform::background::run(platform::Admission::Immediate, |background| {
            const RANKS: usize = 4;
            let released = AtomicUsize::new(0);
            let barrier = Barrier::new(RANKS);

            // Early error path: dropping the guard without calling `take()` runs the parallel
            // teardown closure so all 4 ranks meet on the collective release barrier concurrently.
            let err_path = || -> anyhow::Result<()> {
                let _guard = TeardownGuard::new((0..RANKS).collect(), |ranks| {
                    run_rank_tasks(background, ranks, "guard-test", |_, _| {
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
        });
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
            serving_buckets: Vec::new(),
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

    #[test]
    fn isomorphic_candidate_matches_compiled_golden_identity_despite_manifest_digest_change() {
        use std::collections::BTreeSet;

        let golden_kernels = [0x11_u8; 32];
        let other_kernels = [0x22_u8; 32];
        let golden_options = [0xAA_u8; 32];
        let reformatted_manifest_options = [0xBB_u8; 32];

        let mut verified = BTreeSet::new();
        verified.insert((golden_kernels, golden_options));

        // Exact `(kernel_digest, options_digest)` hit still skips even if `same_golden_modules` is false
        // (e.g., matching a previously admitted non-Gen-0 candidate generation).
        assert!(super::is_isomorphic_candidate(
            golden_kernels,
            golden_options,
            golden_kernels,
            false,
            &verified,
        ));

        // Returning to Gen 0's compiled Wasm module sections (`same_golden_modules == true`) and
        // identical compiled GPU kernel digest skips even when `Cargo.toml` metadata reformatting
        // changed `options_digest_of` (`reformatted_manifest_options != golden_options`).
        assert!(super::is_isomorphic_candidate(
            golden_kernels,
            reformatted_manifest_options,
            golden_kernels,
            true,
            &verified,
        ));

        // Fail closed when any kernel changed, when compiled Wasm modules/options differed, or when
        // either kernel digest is zero.
        assert!(!super::is_isomorphic_candidate(
            other_kernels,
            reformatted_manifest_options,
            golden_kernels,
            true,
            &verified,
        ));
        assert!(!super::is_isomorphic_candidate(
            golden_kernels,
            reformatted_manifest_options,
            golden_kernels,
            false,
            &verified,
        ));
        assert!(!super::is_isomorphic_candidate(
            [0; 32],
            reformatted_manifest_options,
            golden_kernels,
            true,
            &verified,
        ));
        assert!(!super::is_isomorphic_candidate(
            golden_kernels,
            reformatted_manifest_options,
            [0; 32],
            true,
            &verified,
        ));
    }
}

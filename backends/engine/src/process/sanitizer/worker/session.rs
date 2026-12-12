//! Sanitizer worker [`Session`]: pinned Gen 0 `GoldenRef` loading, NVML-bounded `PoisonPool`
//! sizing with reclaim-and-retry, candidate verification orchestration, and orderly teardown.

use std::borrow::Cow;
use std::collections::BTreeSet;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{Context as _, Result, anyhow, bail};
use platform::{Background, DeviceId};
use proto::config::GraphOptions;

use crate::process::control::host::CancelSignal;
use crate::process::topology::ranks::{Backing, LoadedRank, ModelRunner, load_ranks};
use crate::process::updates::generation::same_modules;
use crate::runner::buckets::{Bucket, Buckets};
use crate::storage::pool::{CacheLayout, KvStorage};

use super::super::group::Peers;
use super::super::numeric_gate::{CalibrationBaseline, GateMetrics, GateTally, Verdict, agreement};
use super::super::poison::{PoisonTampering, build_poison_layout};
use super::super::progress::Progress;
use super::super::published::{
    Identity, Publisher, build_digest_of, checkpoint_of, config_digest_of, format_of,
    kernel_digest_of, options_digest_of, weights_digest_of,
};
use super::super::replay::{
    BatchLimits, CalibratedPlan, ReplayBatch, ReplayShape, SuiteOutputs, batch_digest,
    candidate_buckets, select_fitting_batch, smallest_content_bytes,
};
use super::super::{SanitizerSpec, VerifyOutcome};
use super::candidate::{
    Build, Candidate, StagedCandidate, build_remodeled_candidates, build_replaced_candidates,
    compare_operators_offline, golden_kernel_entries, judged, release_candidates,
    same_model_options,
};
use super::memory::{
    discover_sanitizer_placement, measure_sanitizer_bytes, observed_open_overhead, reserve_outside,
    sanitizer_diagnostic_bytes, sanitizer_fixed_bytes, sanitizer_non_arena_bytes,
    sanitizer_region_bytes, settle_nvml_outside, settle_sanitizer_device_since,
    settle_sanitizer_devices,
};
use super::modules::{discover_open_keys, load_golden_modules, preload_open_key_modules};
use super::rank::{
    GoldenRank, init_golden_ranks, open_sanitizer_ranks, reclaim_oversized_ranks, teardown_ranks,
};
use super::replay::{ReplayRun, evaluate_candidate_tally, run_replay_suites};
use super::{Built, Failure, meeting};

/// Sanitizer worker session holding pinned Gen 0 `GoldenRef`, the active real [`CalibratedPlan`]
/// of the pinned batch, the matched-sample [`CalibrationBaseline`], and the configured
/// `memory_limit` enforced authoritatively by Storage Server `DeviceStorage` (`OutsideBound` +
/// `DeviceBound`).
pub(super) struct Session<'a> {
    /// The capability of the sanitizer thread that owns the session: its ranks' storage, modules
    /// and communicators are made and released on that thread or on scoped threads it starts,
    /// including when the session drops without an explicit teardown.
    pub(super) background: &'a Background,
    pub(super) compiler: Arc<crate::modules::kernels::Compiler>,
    pub(super) memory_limit: u64,
    pub(super) offloaded: bool,
    pub(super) ranks: Vec<GoldenRank>,
    /// Every real batch the session was started with: the pinned batch is a form of one of them,
    /// and self-calibration also replays the others that the ranks' memory holds.
    pub(super) batches: Vec<ReplayBatch>,
    /// Token budget of the batches one calibration replays (`sanitizer_config.replay_tokens`).
    pub(super) replay_tokens: usize,
    pub(super) plan: CalibratedPlan,
    pub(super) shape: ReplayShape,
    pub(super) page: u32,
    pub(super) calibration: CalibrationBaseline,
    pub(super) calibrated: bool,
    pub(super) staged: Option<StagedCandidate>,
    pub(super) identity: Identity,
    pub(super) publisher: Publisher,
    pub(super) golden_full_elapsed: Duration,
    /// `(kernel_digest, options_digest)` pairs already verified in this epoch (Gen 0 plus every
    /// admitted candidate generation) for cryptographic isomorphic skip-reverification.
    pub(super) verified_fingerprints: BTreeSet<([u8; 32], [u8; 32])>,
}

impl<'a> Session<'a> {
    /// Loads pinned Gen 0 `GoldenRef` over zero-copy RO shared weights and builds the real
    /// [`CalibratedPlan`] + `PoisonPool` arena within `spec.memory_limit`.
    pub(super) fn load(
        background: &'a Background,
        spec: &mut SanitizerSpec,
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

        let mut launch = prepare_golden_launch(spec);
        let placement = discover_sanitizer_placement(&launch.devices, spec.memory_limit);
        let offloaded = placement.offloaded;
        let weight_sources: Vec<DeviceId> = if offloaded {
            tracing::info!(
                serving = ?launch.devices,
                offload = ?placement.devices,
                "sanitizer offloaded onto idle GPUs with zero-copy P2P read-only weight mapping"
            );
            // Each rank maps its weights from the device the deployment serves it on, so those
            // devices are read, in the ranks' order, before the ranks are placed elsewhere.
            let serving_devices = crate::process::topology::ranks::members(&launch)?
                .into_iter()
                .map(|(_, _, _, device)| device)
                .collect();
            // The deployment places each rank on a serving device; the sanitizer's ranks are
            // the same ranks on the devices it serves instead.
            placement.place(&mut launch);
            serving_devices
        } else {
            Vec::new()
        };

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
            &weight_sources,
        )?;
        let loaded_devices: Vec<DeviceId> = loaded
            .iter()
            .filter_map(|rank| rank.model_runner.device())
            .collect();
        settle_sanitizer_devices(background, &loaded_devices)?;

        let memory_limit = spec.memory_limit;
        let baselines = measure_post_warmup_baselines(&loaded, memory_limit, offloaded)?;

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
            offloaded,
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
        };
        let mut verified_fingerprints = BTreeSet::new();
        if kernel_digest != [0; 32] && options_digest != [0; 32] {
            verified_fingerprints.insert((kernel_digest, options_digest));
        }

        Ok(Self {
            background,
            compiler,
            memory_limit,
            offloaded,
            ranks,
            batches: spec.batches.clone(),
            replay_tokens: spec.replay_tokens,
            plan,
            shape,
            page,
            calibration: CalibrationBaseline::default(),
            calibrated: false,
            staged: None,
            identity,
            publisher,
            golden_full_elapsed,
            verified_fingerprints,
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
        let built = self.build(generation, (stated, golden), cancel);
        let build_ms = verify_began.elapsed().as_millis() as u64;

        let local = match &built {
            Ok(build) => Built {
                failure: None,
                room: 0,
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
                room: failure.room,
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
                    room: unbuilt.room,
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
        let local_isomorphic = cand_kernel_digest != [0; 32]
            && cand_options_digest != [0; 32]
            && self
                .verified_fingerprints
                .contains(&(cand_kernel_digest, cand_options_digest));
        let isomorphic = peers.agree(local_isomorphic, |parts| parts.into_iter().all(|v| v))?;
        if isomorphic {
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

    /// Builds the candidate of `generation` on every local rank.
    ///
    /// The candidate's own storage (its modules, its model's derived storage, its activation
    /// region when it outgrows the Gen 0 one) is taken from the same `memory_limit` the replay
    /// content was sized in. When a request of that storage is refused under the limit, the
    /// failure states the room the candidate needs free beside the replay content
    /// ([`Failure::room`]): on each GPU, the refused total less what the sanitizer held before
    /// the build. Both numbers are exact: the first from the refused request's size, the second
    /// from the sanitizer's accounting. Such a failure is no device fault, whatever the step it
    /// stopped reported.
    fn build(
        &mut self,
        generation: u64,
        stated_golden: (&GraphOptions, &GraphOptions),
        cancel: &CancelSignal,
    ) -> std::result::Result<Build, Failure> {
        self.discard_staged()?;

        // What the sanitizer holds on each rank's GPU before the candidate takes any storage;
        // taking the refusal record leaves it holding only refusals of this build.
        let held: Vec<Option<u64>> = self
            .ranks
            .iter()
            .map(|rank| {
                if let Some(client) = rank.client.as_deref() {
                    client.take_sanitizer_refused_excess(rank.device);
                }
                measure_sanitizer_bytes(rank.device, self.offloaded, "before_candidate")
                    .ok()
                    .flatten()
            })
            .collect();

        let built = self.build_candidates(generation, stated_golden, cancel);
        let Err(mut failure) = built else {
            return built;
        };
        if failure.cancelled {
            return Err(failure);
        }

        let room = self
            .ranks
            .iter()
            .zip(held)
            .filter_map(|(rank, held)| {
                let excess = rank
                    .client
                    .as_deref()?
                    .take_sanitizer_refused_excess(rank.device);
                if excess == 0 {
                    return None;
                }
                Some(
                    self.memory_limit
                        .saturating_add(excess)
                        .saturating_sub(held?),
                )
            })
            .max()
            .unwrap_or(0);
        if room > 0 {
            failure.room = room;
            failure.poisoned = false;
        }
        Err(failure)
    }

    fn build_candidates(
        &mut self,
        generation: u64,
        (stated, golden): (&GraphOptions, &GraphOptions),
        cancel: &CancelSignal,
    ) -> std::result::Result<Build, Failure> {
        let background = self.background;
        let sources = Arc::new(
            crate::modules::sources(&stated.builtins, stated.package.as_ref(), None)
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
                (self.memory_limit, self.offloaded),
                cancel,
            )?,
            false => build_remodeled_candidates(
                background,
                &mut self.ranks,
                &self.compiler,
                &self.plan.full.buckets,
                generation,
                (&sources, stated),
                (self.memory_limit, self.offloaded),
                cancel,
            )?,
        };
        Ok(Build { candidates })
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
            (self.memory_limit, self.offloaded),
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
                (self.memory_limit, self.offloaded),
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

    /// Performs orderly in-process teardown of every rank's sanitizer GPU resources inside the
    /// sanitizer's isolated [`platform::StreamScope`] and [`platform::private::PrivateScope`]
    /// without touching live serving's primary contexts, streams, or VMM pools.
    ///
    /// When `poisoned` is true (a rank suffered a sticky hardware GPU fault), skips collective
    /// `ncclCommDestroy` so teardown cannot hang on a faulted context, while still releasing
    /// outside-quota ledger reservations cleanly.
    pub(super) fn teardown(mut self, poisoned: bool) {
        let background = self.background;
        let began = Instant::now();
        let devices: Vec<DeviceId> = self.ranks.iter().map(|rank| rank.device).collect();
        let _ = self.discard_staged();
        let ranks = std::mem::take(&mut self.ranks);
        let private_guards = teardown_ranks(background, ranks, self.memory_limit, poisoned);

        let _ = self.compiler.release_unused_images();
        let _ = crate::modules::release_unused_modules();
        if !poisoned {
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
            poisoned,
            elapsed_ms = began.elapsed().as_millis() as u64,
            "in-process sanitizer completed orderly teardown"
        );
    }
}

impl Drop for Session<'_> {
    fn drop(&mut self) {
        // If `Session` unwinds without an explicit `Session::teardown` call (e.g. a broken IPC
        // send), drop any staged candidate runners first so cloned transport region leases clear
        // before tearing down the golden ranks' expert-exchange transports in parallel. The
        // release runs on the session's own thread, with the capability it borrows.
        let background = self.background;
        self.staged = None;
        let ranks = std::mem::take(&mut self.ranks);
        if !ranks.is_empty() {
            let devices: Vec<DeviceId> = ranks.iter().map(|rank| rank.device).collect();
            let private_guards = teardown_ranks(background, ranks, self.memory_limit, false);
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

/// Sizes the sanitizer's replay content within `spec.memory_limit`, opens ranks, runs the Gen 0
/// `golden_full` pass, and reclaims/retries with exact measured baselines if first-forward
/// driver initialization exceeds the limit.
///
/// The limit holds two kinds of storage. The required storage is what the session cannot run
/// without: what loading the Gen 0 reference left on each GPU (`baselines`, measured) and the
/// room the candidate needs for its own storage (`spec.candidate_room`, measured by an earlier
/// attempt of the verification and agreed across the session's hosts). The replay content is
/// what the session selects: the real batch (its rows and their tokens), whose `PoisonPool`
/// arena, KV structures, activation region and slot buffers are sized exactly. The content is
/// selected within what the required storage leaves, so the Gen 0 side never takes the
/// candidate's room. When the required storage leaves less than the smallest real batch takes,
/// the error states each part in bytes; no content is tried and nothing is sent to the Storage
/// Server's admission queue.
fn size_and_warm_golden(
    background: &Background,
    spec: &SanitizerSpec,
    mut baselines: Vec<u64>,
    loaded: &mut [LoadedRank],
    (shape, page): (&ReplayShape, u32),
    offloaded: bool,
    progress: &Progress,
    peers: &Peers,
) -> Result<(Vec<GoldenRank>, CalibratedPlan, Duration)> {
    let memory_limit = spec.memory_limit;
    let cancel = peers.cancel_signal();
    // Only the leader's spec states the candidate's room; every host leaves the most stated.
    let candidate_room = peers
        .agree(spec.candidate_room, |parts| {
            parts.into_iter().max().unwrap_or(0)
        })
        .map_err(|failure| anyhow!(failure.reason))?;
    // What the Gen 0 side may hold on a GPU: the limit less the candidate's room.
    let content_limit = memory_limit.saturating_sub(candidate_room);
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
        peers
            .check_cancelled()
            .map_err(|failure| anyhow!(failure.reason))?;
        let agreed_avail =
            agreed_avail_bytes(content_limit, &baselines, &measured_open_overheads, peers)?;
        let non_arena_for_plan = |selected_slots: u32, selected_buckets: &[Bucket]| -> u64 {
            sanitizer_non_arena_bytes(background, loaded, selected_slots, selected_buckets)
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
            let loaded_bytes = baselines
                .iter()
                .zip(&measured_open_overheads)
                .map(|(&baseline, &overhead)| baseline.saturating_add(overhead))
                .max()
                .unwrap_or(0);
            let smallest =
                smallest_content_bytes(&spec.batches, &layout, shape, non_arena_for_plan)
                    .map_or_else(
                        || "no real batch has a replayable row".to_owned(),
                        |bytes| format!("the smallest real replay batch takes {bytes} bytes"),
                    );
            anyhow!(
                "no real ReplayBuffer batch fits within sanitizer_config.memory_limit \
                 ({memory_limit} bytes): loading the Gen 0 reference holds {loaded_bytes} bytes \
                 on this host's fullest GPU, the candidate's own storage needs \
                 {candidate_room} bytes, which leaves {agreed_avail} bytes for replay content \
                 on the session's fullest GPU, and {smallest} \
                 (max_rows_cap={max_rows_cap:?}, max_tokens_cap={max_tokens_cap:?}, \
                 replay_tokens={})",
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
            background,
            loaded,
            selected_slots,
            poison_layout.total_bytes,
            &plan.all_buckets,
            &baselines,
            (memory_limit, offloaded),
            cancel,
        )?;

        tracing::info!(
            batch_seq = plan.batch.seq,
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
        let mut ranks = TeardownGuard::new(
            init_golden_ranks(
                background,
                loaded,
                memories,
                watches,
                &plan.full.pages,
                arena_budget,
            )?,
            move |ranks| {
                let private_guards = teardown_ranks(background, ranks, memory_limit, false);
                let _ = platform::reclaim::flush(background);
                for guard in private_guards {
                    guard.retire(background);
                }
            },
        );

        // Execute `golden_full` (graphed on decode/repeated buckets over least-priority full-SM
        // primary-context streams) to warm first-launch driver handles, check bystander
        // `PoisonPool` integrity on the Gen 0 baseline, and verify exact sanitizer memory stays
        // strictly within `memory_limit`.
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
            },
            peers,
        )?;
        let full_elapsed = full_began.elapsed();

        let mut local_measured: Vec<(DeviceId, Option<u64>)> = Vec::with_capacity(ranks.len());
        let mut local_over: Option<u64> = None;
        for (rank, loaded_rank) in ranks.iter().zip(loaded.iter()) {
            let measured = measure_sanitizer_bytes(rank.device, offloaded, "after_golden_full")?;
            let rank_diag =
                sanitizer_diagnostic_bytes(background, loaded_rank, &plan.full.buckets)?;
            if let Some(bytes) = measured {
                let peak_with_diag = bytes.saturating_add(rank_diag);
                if peak_with_diag > content_limit {
                    local_over =
                        Some(local_over.map_or(peak_with_diag, |prev| prev.max(peak_with_diag)));
                }
            }
            local_measured.push((rank.device, measured));
        }
        let any_over = peers
            .agree(local_over, |parts| parts.into_iter().flatten().max())
            .map_err(|failure| anyhow!(failure.reason))?;

        if let Some(peak_measured) = any_over {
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
                    peak_measured,
                    limit = memory_limit,
                    candidate_room,
                    "first-forward sanitizer storage plus exact offline diagnostic scratch exceeded sanitizer_config.memory_limit less the candidate's room; reclaiming PoisonPool/runner and retrying with exact measured baseline"
                );
                let reclaim_snaps: Vec<Option<platform::private::DriverSnapshot>> = loaded
                    .iter()
                    .map(|rank| {
                        rank.model_runner
                            .device()
                            .and_then(platform::private::snapshot_driver)
                    })
                    .collect();
                reclaim_oversized_ranks(
                    background,
                    ranks.take(),
                    loaded,
                    &meta_caches,
                    &base_model_runners,
                );
                platform::reclaim::flush(background)
                    .context("flushing reclaimed sanitizer PoisonPool/runner allocations")?;
                remeasure_after_reclaim(
                    background,
                    (memory_limit, offloaded),
                    &mut baselines,
                    &mut measured_open_overheads,
                    loaded,
                    &local_measured,
                    &reclaim_snaps,
                    (selected_slots, prev_arena, &plan.all_buckets),
                )?;
                let next_avail =
                    agreed_avail_bytes(content_limit, &baselines, &measured_open_overheads, peers)?;
                if let Some((next_rows, next_tokens)) = next_retry_caps(
                    background,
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
                // Release `Item::Sanitizer` cleanly to 0 and fail fast instead of sending an
                // unsatisfiable `bytes > memory_limit` reservation into Storage Server (`#2036`).
                for rank in loaded.iter() {
                    if let Some(device) = rank.model_runner.device() {
                        let _ = reserve_outside(rank.client.as_deref(), device, 0, memory_limit);
                    }
                }
                bail!(
                    "sanitizer exceeded sanitizer_config.memory_limit ({memory_limit} bytes, of \
                     which the candidate's own storage needs {candidate_room}; peak \
                     {peak_measured}) even at minimum row count and compact PoisonPool guards"
                );
            }
            for rank in loaded.iter() {
                if let Some(device) = rank.model_runner.device() {
                    let _ = reserve_outside(rank.client.as_deref(), device, 0, memory_limit);
                }
            }
            bail!(
                "sanitizer exceeded sanitizer_config.memory_limit ({memory_limit} bytes, of which \
                 the candidate's own storage needs {candidate_room}; peak {peak_measured}) at \
                 minimum shape"
            );
        }

        let devices: Vec<DeviceId> = local_measured.iter().map(|&(device, _)| device).collect();
        settle_sanitizer_devices(background, &devices)?;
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

/// The bytes every GPU of the session has for replay content: the least, over the session's
/// ranks, of `content_limit` (the limit less the candidate's room) less what the rank's GPU
/// holds once the Gen 0 reference is loaded.
fn agreed_avail_bytes(
    content_limit: u64,
    baselines: &[u64],
    measured_open_overheads: &[u64],
    peers: &Peers,
) -> Result<u64> {
    let min_avail_bytes = baselines
        .iter()
        .zip(measured_open_overheads)
        .map(|(&baseline, &overhead)| {
            content_limit.saturating_sub(baseline.saturating_add(overhead))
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
    background: &Background,
    (memory_limit, offloaded): (u64, bool),
    baselines: &mut [u64],
    measured_open_overheads: &mut [u64],
    loaded: &[LoadedRank],
    local_measured: &[(DeviceId, Option<u64>)],
    reclaim_snaps: &[Option<platform::private::DriverSnapshot>],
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
        let snap = reclaim_snaps.get(idx).copied().flatten();
        settle_sanitizer_device_since(background, device, snap)?;
        let post_reclaim = settle_nvml_outside(
            rank.client.as_deref(),
            device,
            offloaded,
            "after_reclaim_driver_warmup",
            memory_limit,
        )?;
        *baseline_slot = post_reclaim.unwrap_or(0);
        let prev_fixed = sanitizer_fixed_bytes(rank, selected_slots).unwrap_or(0);
        let prev_region =
            sanitizer_region_bytes(background, rank, selected_slots, all_buckets).unwrap_or(0);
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
            post_reclaim_bytes = ?post_reclaim,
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
    background: &Background,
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
                sanitizer_non_arena_bytes(background, loaded, selected_slots, selected_buckets)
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
    spec: &mut SanitizerSpec,
    launch: &proto::config::EngineArgs,
    compiler: &crate::modules::kernels::Compiler,
    model_runners: Vec<ModelRunner>,
    preloaded_devices: &[DeviceId],
    weight_sources: &[DeviceId],
) -> Result<Vec<LoadedRank>> {
    let open_keys = discover_open_keys(background, &model_runners);
    let rank_meeting = meeting(spec)?;
    if open_keys.as_ref().is_some_and(BTreeSet::is_empty) {
        let mut loaded = load_ranks(
            background,
            model_runners,
            Backing::Sanitizer {
                storage: &spec.storage,
                compiler: None,
                engine_id: super::super::SANITIZER_ENGINE_ID,
                memory_limit: spec.memory_limit,
                weight_sources,
            },
            launch,
            rank_meeting,
        )?;
        load_golden_modules(background, compiler, &mut loaded)?;
        Ok(loaded)
    } else {
        preload_open_key_modules(
            background,
            compiler,
            &model_runners,
            launch,
            preloaded_devices,
            open_keys,
        )?;
        let loaded = load_ranks(
            background,
            model_runners,
            Backing::Sanitizer {
                storage: &spec.storage,
                compiler: Some(compiler),
                engine_id: super::super::SANITIZER_ENGINE_ID,
                memory_limit: spec.memory_limit,
                weight_sources,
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

fn measure_post_warmup_baselines(
    loaded: &[LoadedRank],
    memory_limit: u64,
    offloaded: bool,
) -> Result<Vec<u64>> {
    let mut baselines: Vec<u64> = Vec::with_capacity(loaded.len());
    for rank in loaded {
        let device = rank
            .model_runner
            .device()
            .context("a sanitizer rank serves no device")?;
        let measured = settle_nvml_outside(
            rank.client.as_deref(),
            device,
            offloaded,
            "load_golden_ref",
            memory_limit,
        )?;
        let baseline = measured.unwrap_or(0);
        baselines.push(baseline);
        tracing::info!(
            device = device.0,
            post_warmup_bytes = ?measured,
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
}

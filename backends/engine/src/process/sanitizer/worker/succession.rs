//! Pinned Gen 0 `GoldenRef` matched-sample `B/2 + B/2` self-calibration, `HSB1` reference
//! publishing, and cross-epoch succession verification (`Session::succeed`).

use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

use super::super::Succession;
use super::super::group::Peers;
use super::super::numeric_gate::{CalibrationBaseline, GateTally, evaluate_gate};
use super::super::replay::{StepOutputs, SuiteOutputs, batch_digest, is_verbatim_row_prefix};
use super::ipc::Failure;
use super::memory::settle_nvml_outside;
use super::replay::{
    ReplayRun, merge_calibration_baselines, needs_forced_rerun, project_forced_for_half,
    project_published_row_prefix, run_replay_suites, run_replay_suites_with_forced,
};
use super::session::Session;

impl Session {
    /// Looks up an already-published calibrated Gen 0 `GoldenRef` baseline for this exact epoch
    /// identity and active `batch_digest`, returning `Ok(true)` when every peer agrees on a
    /// non-empty (`rows > 0`) baseline.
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
    pub(super) fn ensure_calibrated_for_publish(
        &mut self,
        peers: &Peers,
    ) -> std::result::Result<(), Failure> {
        if self.reuse_published_calibration(peers, false)? {
            return Ok(());
        }
        let _ = self.ensure_calibrated(peers)?;
        Ok(())
    }

    /// Publishes pinned Gen 0 `GoldenRef` outputs and a non-empty `B/2 + B/2` self-calibration
    /// baseline on this host's Storage Server for cross-epoch comparison. Skips redundant rewrites
    /// when this exact epoch identity and pinned batch already hold a calibrated publication.
    pub(super) fn publish(&mut self, peers: &Peers) -> std::result::Result<(), Failure> {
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
    pub(super) fn ensure_calibrated(
        &mut self,
        peers: &Peers,
    ) -> std::result::Result<Duration, Failure> {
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
            let turnstile = self
                .turnstile
                .as_deref()
                .map(|client| (client, self.step_timeout));
            let results = run_replay_suites_with_forced(
                &mut self.ranks,
                None,
                half_plan,
                &half_forced,
                ReplayRun {
                    phase,
                    verify_poison: false,
                },
                turnstile,
                peers,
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

    /// Compares this epoch against its predecessor epoch's published `GoldenRef` reference on the
    /// exact same real `ReplayBatch` using matched-sample `B/2` self-calibrated [`evaluate_gate`].
    ///
    /// When the checkpoint or weight format changed, reports `Succession::Uncompared` so the new
    /// epoch rebuilds its own Gen 0 `GoldenRef`.
    pub(super) fn succeed(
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
        let turnstile = self
            .turnstile
            .as_deref()
            .map(|client| (client, self.step_timeout));
        let forced_results = if rerun {
            Some(
                run_replay_suites(
                    &mut self.ranks,
                    None,
                    &self.plan.full,
                    Some(&forced_skeleton),
                    ReplayRun {
                        phase: "succeed_cross_epoch",
                        verify_poison: true,
                    },
                    turnstile,
                    peers,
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
}

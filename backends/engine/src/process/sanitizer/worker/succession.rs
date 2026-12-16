//! Pinned Gen 0 `GoldenRef` matched-sample self-calibration over the session's real batches,
//! `HSB1` reference publishing, and cross-epoch succession verification (`Session::succeed`).

use std::sync::Arc;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

use crate::runner::Forward;
use crate::runner::graphs::Profiles;

use super::super::Succession;
use super::super::group::Peers;
use super::super::numeric_gate::{CalibrationBaseline, GateMetrics, Verdict, evaluate_gate};
use super::super::poison::PoisonTampering;
use super::super::published::Speculation;
use super::super::replay::{
    CalibratedPlan, ReplayPlan, ReplayShape, StepOutputs, SuiteOutputs, batch_digest,
    calibration_batches, is_verbatim_row_prefix,
};
use super::Failure;
use super::candidate::{build_remodeled_candidates, needs_wider_pages, release_candidates};
use super::memory::settle_sanitizer_outside;
use super::replay::{
    CalibrationTally, ReplayRun, calibrate, calibrate_forced_pinned, merge_calibration_baselines,
    needs_forced_rerun, project_published_row_prefix, resolve_publish_baseline, run_replay_suites,
    run_replay_suites_with_forced, tally_against_predecessor,
};
use super::session::Session;

/// Whether an already-published calibration baseline is sufficient to reuse without running
/// multi-batch `B/2` self-calibration again: always sufficient when the session holds no
/// additional fitting real batches (`!has_further`), or when the published baseline already
/// calibrated multiple real batches (`existing.batches > 1`).
pub(in crate::process::sanitizer) fn published_calibration_is_sufficient(
    existing: &CalibrationBaseline,
    has_further: bool,
) -> bool {
    !has_further || existing.batches > 1
}

impl Session<'_> {
    /// Reads an already-published calibrated Gen 0 `GoldenRef` baseline for this exact epoch
    /// identity (and optionally active `batch_digest`) across peers. Propagates Storage Server /
    /// I/O read failures as `Err(Failure)` rather than swallowing them into empty defaults.
    fn read_published_calibration(
        &mut self,
        peers: &Peers,
        require_batch_match: bool,
    ) -> std::result::Result<Option<CalibrationBaseline>, Failure> {
        let active_digest = batch_digest(&self.plan.batch);
        let local: std::result::Result<CalibrationBaseline, String> = if self.calibration.rows > 0 {
            Ok(self.calibration)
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
                        && existing.calibration.rows > 0
                        && existing.calibration.non_finite_rows == 0
                        && existing.calibration.eps_nat_max.is_finite()
                        && existing.calibration.eps_nat_mean.is_finite() =>
                {
                    Ok(existing.calibration)
                }
                Ok(_) => Ok(CalibrationBaseline::default()),
                Err(error) => Err(format!(
                    "reading epoch {epoch}'s published sanitizer reference failed: {error:#}"
                )),
            }
        } else {
            Ok(CalibrationBaseline::default())
        };

        let agreed = peers.agree(local, |parts| {
            let mut cals = Vec::with_capacity(parts.len());
            for part in parts {
                match part {
                    Ok(cal) => cals.push(cal),
                    Err(reason) => return Err(reason),
                }
            }
            Ok(merge_calibration_baselines(cals))
        })?;
        match agreed {
            Ok(cal) if cal.rows > 0 => Ok(Some(cal)),
            Ok(_) => Ok(None),
            Err(reason) => Err(Failure {
                reason,
                poisoned: false,
                agreed: true,
                cancelled: false,
            }),
        }
    }

    /// Ensures `self.calibration` carries a real self-calibration baseline (`rows > 0`, finite)
    /// matching `self.plan.batch`'s digest before publishing an `HSB1` reference, using the
    /// shared production selector [`resolve_publish_baseline`].
    ///
    /// When `expand_single_batch` is `true` (explicit `PublishReference` during `HoldSanitizer`),
    /// a previously published single-batch calibration (`batches <= 1`) is expanded across
    /// [`Self::further_calibration_batches`] whenever additional real batches fit in the session.
    pub(super) fn ensure_calibrated_for_publish(
        &mut self,
        peers: &Peers,
        expand_single_batch: bool,
    ) -> std::result::Result<(), Failure> {
        let mut published_existing = self.read_published_calibration(peers, true)?;
        if expand_single_batch
            && self.calibration.rows == 0
            && let Some(existing) = published_existing
            && existing.batches <= 1
        {
            let has_further = !self.further_calibration_batches(peers)?.is_empty();
            if !published_calibration_is_sufficient(&existing, has_further) {
                published_existing = None;
            }
        }
        let (baseline, _) = resolve_publish_baseline(self.calibration, published_existing, || {
            let _ = self.ensure_calibrated(peers)?;
            Ok(self.calibration)
        })?;
        self.calibration = baseline;
        self.calibrated = true;
        Ok(())
    }

    /// Publishes pinned Gen 0 `GoldenRef` outputs and a non-empty self-calibration baseline,
    /// which states the batches, bisections and rows it was measured on, on this host's Storage
    /// Server for cross-epoch comparison. Propagates Storage Server / I/O errors instead of
    /// silently ignoring failed reads or writes.
    pub(super) fn publish(&mut self, peers: &Peers) -> std::result::Result<(), Failure> {
        self.publish_inner(peers, false)
    }

    /// Publishes pinned Gen 0 `GoldenRef` for `HoldSanitizer` (`PublishReference`), expanding a
    /// single-batch published calibration (`batches <= 1`) across additional live real batches
    /// whenever the session carries them and they fit within `sanitizer_config.replay_tokens`.
    pub(super) fn publish_for_hold(&mut self, peers: &Peers) -> std::result::Result<(), Failure> {
        self.publish_inner(peers, true)
    }

    fn publish_inner(
        &mut self,
        peers: &Peers,
        expand_single_batch: bool,
    ) -> std::result::Result<(), Failure> {
        self.ensure_calibrated_for_publish(peers, expand_single_batch)?;
        let Some(outputs) = self
            .ranks
            .iter()
            .find_map(|rank| rank.golden_outputs.as_ref())
        else {
            return Ok(());
        };
        let epoch = self.publisher.epoch();
        let active_digest = batch_digest(&self.plan.batch);
        match self.publisher.read(epoch) {
            Ok(Some(existing))
                if self
                    .identity
                    .uncompared(&existing.identity, epoch)
                    .is_none()
                    && existing.identity.batch_digest == active_digest
                    && existing.calibration.rows > 0
                    && existing.calibration.batches >= self.calibration.batches =>
            {
                return Ok(());
            }
            Ok(_) => {}
            Err(error) => {
                return Err(Failure::clean(format!(
                    "reading epoch {epoch}'s Gen 0 GoldenRef reference before publish failed: \
                     {error:#}"
                )));
            }
        }
        self.publisher
            .publish(&self.identity, &self.plan.batch, outputs, &self.calibration)
            .map_err(|error| {
                Failure::clean(format!(
                    "publishing epoch {epoch}'s Gen 0 GoldenRef reference failed: {error:#}"
                ))
            })?;
        Ok(())
    }

    /// Plans of the real batches this session calibrates beside its pinned batch
    /// ([`calibration_batches`]), agreed across the session's hosts.
    ///
    /// The ranks keep the memory they were opened with for the pinned plan. Another batch joins
    /// when that memory holds it exactly: its slots and pages lie within the pinned plan's, and
    /// on every rank the profiled activation region and input values of its buckets reach no
    /// further than the region the rank holds and the input values the pinned plan's buckets
    /// take.
    fn further_calibration_batches(
        &self,
        peers: &Peers,
    ) -> std::result::Result<Vec<CalibratedPlan>, Failure> {
        // `(profiles, input tensor bytes, held activation region bytes)` of each local rank.
        let held: Vec<(Profiles, u64, u64)> = self
            .ranks
            .iter()
            .map(|rank| {
                let runner = service::lock(&rank.runner);
                let graphs = Forward::graphs(&*runner);
                (
                    graphs.profiles(),
                    graphs.inputs_bytes(),
                    rank.region_bytes as u64,
                )
            })
            .collect();
        let pinned_buckets = &self.plan.all_buckets;

        let mut further = calibration_batches(
            &self.batches,
            &self.plan,
            &self.shape,
            self.page,
            self.replay_tokens,
            |plan| {
                held.iter().all(|(profiles, inputs, region_bytes)| {
                    profiles.region_bytes_for(*inputs, &plan.all_buckets) <= *region_bytes
                        && profiles.input_peak_for(&plan.all_buckets)
                            <= profiles.input_peak_for(pinned_buckets)
                })
            },
        );

        // The hosts of a session replay each plan in lockstep, so they calibrate the batches
        // every host selected alike: the longest common prefix of the hosts' selections.
        let selected: Vec<[u8; 32]> = further
            .iter()
            .map(|plan| batch_digest(&plan.batch))
            .collect();
        let agreed = peers.agree(selected, |parts| {
            let mut hosts = parts.into_iter();
            let mut common = hosts.next().unwrap_or_default();
            for host in hosts {
                let alike = common
                    .iter()
                    .zip(&host)
                    .take_while(|(one, other)| one == other)
                    .count();
                common.truncate(alike);
            }
            common.len()
        })?;
        further.truncate(agreed);
        Ok(further)
    }

    /// Lazily runs matched-sample self-calibration (`eps_nat_max`, `eps_nat_mean`) on pinned
    /// Gen 0 `GoldenRef`: every bisection of the pinned batch against the `golden_full` outputs
    /// computed during [`Session::load`], and every bisection of each further real batch
    /// ([`Self::further_calibration_batches`]) against a full pass of that batch. The baseline is
    /// the maximum and the mean over every scored row of all of them.
    ///
    /// Reuses this epoch's already-published calibrated baseline when the active batch digest
    /// matches verbatim; no-op when this session has already calibrated. Runs on the sanitizer's
    /// own least-priority streams like every other replay of the session.
    pub(super) fn ensure_calibrated(
        &mut self,
        peers: &Peers,
    ) -> std::result::Result<Duration, Failure> {
        let background = self.background;
        if self.calibrated && self.calibration.rows > 0 {
            return Ok(Duration::ZERO);
        }
        let began = Instant::now();
        let further = self.further_calibration_batches(peers)?;
        if let Some(reused) = self.read_published_calibration(peers, true)?
            && published_calibration_is_sufficient(&reused, !further.is_empty())
        {
            self.calibration = reused;
            self.calibrated = true;
            tracing::info!(
                eps_nat_max = self.calibration.eps_nat_max,
                eps_nat_mean = self.calibration.eps_nat_mean,
                batches = self.calibration.batches,
                bisections = self.calibration.bisections,
                rows = self.calibration.rows,
                requests = self.calibration.requests,
                batch_seq = self.plan.batch.seq,
                "sanitizer reused published pinned Gen 0 GoldenRef B/2 self-calibration"
            );
            return Ok(Duration::ZERO);
        }

        // The pinned batch's halves are teacher-forced onto each rank's `golden_full` outputs so
        // `eps_nat` measures single-step FP / MoE-routing variance at identical token prefixes.
        // The outputs leave the ranks while the ranks replay and return to them whether or not
        // the replay succeeded.
        let pinned_full: Vec<Option<SuiteOutputs>> = self
            .ranks
            .iter_mut()
            .map(|rank| rank.golden_outputs.take())
            .collect();
        let gpu_budget_fraction = self.gpu_budget_fraction;
        let ranks = &mut self.ranks;
        let replayed = calibrate(&self.plan, &pinned_full, &further, |plan, forced, phase| {
            peers.check_cancelled()?;
            let results = run_replay_suites_with_forced(
                background,
                ranks.as_mut_slice(),
                None,
                plan,
                forced,
                ReplayRun {
                    phase,
                    verify_poison: false,
                    gpu_budget_fraction,
                },
                peers,
            )
            .map_err(|error| {
                if peers.cancel_signal().is_cancelled() {
                    Failure::cancelled(format!("{error:#}"))
                } else {
                    Failure::poisoned(format!("{error:#}"))
                }
            })?;
            Ok(results.into_iter().map(|(outputs, _)| outputs).collect())
        });
        for (rank, full) in self.ranks.iter_mut().zip(pinned_full) {
            rank.golden_outputs = full;
        }
        let tally = replayed?;
        let calibration = self.finish_calibration(
            tally,
            peers,
            "after_golden_calibration",
            "GoldenRef B/2 self-calibration",
        )?;
        self.calibration = calibration;
        self.calibrated = true;
        let elapsed = began.elapsed();
        tracing::info!(
            eps_nat_max = calibration.eps_nat_max,
            eps_nat_mean = calibration.eps_nat_mean,
            batches = calibration.batches,
            bisections = calibration.bisections,
            rows = calibration.rows,
            requests = calibration.requests,
            session_batches = self.batches.len(),
            elapsed_ms = elapsed.as_millis() as u64,
            "sanitizer completed pinned Gen 0 GoldenRef B/2 self-calibration"
        );
        Ok(elapsed)
    }

    /// Settles device state outside the sanitizer, agrees the local calibration tally across
    /// peers, and rejects any empty, incomplete, or non-finite baseline.
    fn finish_calibration(
        &self,
        tally: CalibrationTally,
        peers: &Peers,
        settle_label: &'static str,
        description: &'static str,
    ) -> std::result::Result<CalibrationBaseline, Failure> {
        for rank in &self.ranks {
            let _ = settle_sanitizer_outside(rank.client.as_deref(), rank.device, settle_label)
                .map_err(|error| Failure::clean(format!("{error:#}")))?;
        }

        let calibration = peers.agree(tally, |parts| {
            let mut iter = parts.into_iter();
            let mut merged = iter.next().unwrap_or_default();
            for later in iter {
                merged.merge(later);
            }
            merged.into_calibration()
        })?;
        if calibration.rows == 0
            || calibration.non_finite_rows > 0
            || !calibration.eps_nat_max.is_finite()
            || !calibration.eps_nat_mean.is_finite()
        {
            return Err(Failure::poisoned(format!(
                "{description} produced invalid or incomplete baseline \
                 (batches={}, bisections={}, rows={}, non_finite_rows={}, eps_nat_max={}, \
                 eps_nat_mean={})",
                calibration.batches,
                calibration.bisections,
                calibration.rows,
                calibration.non_finite_rows,
                calibration.eps_nat_max,
                calibration.eps_nat_mean,
            )));
        }
        Ok(calibration)
    }

    /// Runs matched-sample `B/2` self-calibration on `forced_full` (this epoch's full-batch
    /// outputs from `succeed_cross_epoch`, teacher-forced onto `teacher`, the predecessor's
    /// trajectory).
    ///
    /// Called by [`Self::succeed`] whenever `rerun == true` (`T_target != T_prev`):
    /// `self.calibration` calibrates `rank.golden_outputs` (`T_target`) for publishing this
    /// epoch's own `GoldenRef`, whereas this method measures `target`'s true `B/2` natural
    /// variance on the exact forced trajectory `T_prev` scored against `predecessor`.
    fn calibrate_forced(
        &mut self,
        forced_full: &[Option<SuiteOutputs>],
        teacher: &SuiteOutputs,
        peers: &Peers,
    ) -> std::result::Result<(Duration, CalibrationBaseline), Failure> {
        let began = Instant::now();
        let background = self.background;
        let gpu_budget_fraction = self.gpu_budget_fraction;
        let ranks = &mut self.ranks;
        let tally =
            calibrate_forced_pinned(&self.plan, forced_full, teacher, |plan, forced, phase| {
                peers.check_cancelled()?;
                let results = run_replay_suites_with_forced(
                    background,
                    ranks.as_mut_slice(),
                    None,
                    plan,
                    forced,
                    ReplayRun {
                        phase,
                        verify_poison: false,
                        gpu_budget_fraction,
                    },
                    peers,
                )
                .map_err(|error| {
                    if peers.cancel_signal().is_cancelled() {
                        Failure::cancelled(format!("{error:#}"))
                    } else {
                        Failure::poisoned(format!("{error:#}"))
                    }
                })?;
                Ok(results.into_iter().map(|(outputs, _)| outputs).collect())
            })?;

        let calibration = self.finish_calibration(
            tally,
            peers,
            "after_forced_calibration",
            "forced cross-epoch B/2 self-calibration",
        )?;
        let elapsed = began.elapsed();
        tracing::info!(
            eps_nat_max = calibration.eps_nat_max,
            eps_nat_mean = calibration.eps_nat_mean,
            batches = calibration.batches,
            bisections = calibration.bisections,
            rows = calibration.rows,
            requests = calibration.requests,
            elapsed_ms = elapsed.as_millis() as u64,
            "sanitizer completed matched-sample forced-trajectory B/2 self-calibration"
        );
        Ok((elapsed, calibration))
    }

    /// Compares this epoch against its predecessor epoch's published `GoldenRef` reference on the
    /// exact same real `ReplayBatch` using matched-sample self-calibrated [`evaluate_gate`].
    ///
    /// When the checkpoint or weight format changed, reports `Succession::Uncompared` so the new
    /// epoch rebuilds its own Gen 0 `GoldenRef`.
    pub(super) fn succeed(
        &mut self,
        predecessor: u64,
        tolerance: f64,
        peers: &Peers,
    ) -> std::result::Result<Succession, Failure> {
        let background = self.background;
        peers.check_cancelled()?;
        #[derive(Clone, Serialize, Deserialize)]
        enum LocalReference {
            /// This host holds a compatible published `GoldenRef` for `predecessor`; carries only
            /// the tiny teacher-forcing skeleton (`chosen`/`futures`/`lengths`, empty `logits`)
            /// to broadcast to newly-joined peer hosts (e.g., `r1` during `TP4(r0) -> TP8(r0+r1)`),
            /// plus whether the predecessor identity is cryptographically isomorphic to `self`.
            Found {
                skeleton: SuiteOutputs,
                isomorphic: bool,
                pred_cal: CalibrationBaseline,
            },
            /// This host read a published reference whose checkpoint, format, or replay batch
            /// legitimately changed, requiring a fresh `GoldenRef` (`Succession::Uncompared`).
            Incompatible(String),
            /// Reading the published reference from host Storage Server failed due to an I/O,
            /// storage, or decode error: MUST fail the update, NEVER downgrade to `Uncompared`.
            ReadError(String),
            /// Predecessor published no reference on this host (expected on newly-joined hosts in
            /// cross-host expansion; only causes `Uncompared` if NO participating host has one).
            Missing(String),
            /// No rank on this host computes logits.
            NoLogits,
        }

        #[derive(Clone, Serialize, Deserialize)]
        enum AgreedReference {
            Found {
                skeleton: SuiteOutputs,
                isomorphic: bool,
                pred_cal: CalibrationBaseline,
            },
            Uncompared(String),
            ReadError(String),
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
                    let isomorphic = self.identity.isomorphic_to(&read_pub.identity)
                        && read_pub.calibration.rows > 0;
                    let compat = match self.identity.uncompared(&read_pub.identity, predecessor) {
                        None => Ok(()),
                        Some(reason) => {
                            // When checkpoint and weight format match, and a successor layout
                            // whose replay shapes serve fewer decode rows narrowed only the row
                            // count to a verbatim prefix `0..k` of the predecessor's batch, project
                            // the predecessor's scored logits and teacher-forcing outputs onto
                            // those exact `k` rows instead of skipping cross-epoch `NumericGate`
                            // verification.
                            if self.identity.same_weights(&read_pub.identity)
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
                                    "narrowed replay batch from {} to {} verbatim rows the \
                                     target's replay shapes serve",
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
                            let pred_cal = read_pub.calibration;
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
                                        places: step.places.clone(),
                                        inputs: step.inputs.clone(),
                                    })
                                    .collect(),
                            };
                            published = Some(read_pub);
                            LocalReference::Found {
                                skeleton,
                                isomorphic: isomorphic && narrowed_note.is_none(),
                                pred_cal,
                            }
                        }
                    }
                }
                Ok(None) => LocalReference::Missing(format!(
                    "epoch {predecessor} published no sanitizer reference on the host of rank {}",
                    self.ranks[0].model_runner.rank()
                )),
                Err(error) => LocalReference::ReadError(format!(
                    "reading epoch {predecessor}'s sanitizer reference on the host of rank {} \
                     failed: {error:#}",
                    self.ranks[0].model_runner.rank()
                )),
            }
        };

        let agreed_forced = peers.agree(local_ref, |parts| {
            let mut found = None;
            let mut first_incompatible = None;
            let mut first_missing = None;
            let mut any_found = false;
            let mut all_isomorphic = true;
            let mut cals = Vec::new();
            for part in parts {
                match part {
                    // Storage/I/O read errors take highest priority and MUST fail the update.
                    LocalReference::ReadError(reason) => return AgreedReference::ReadError(reason),
                    LocalReference::Incompatible(reason) => {
                        if first_incompatible.is_none() {
                            first_incompatible = Some(reason);
                        }
                    }
                    LocalReference::Found {
                        skeleton,
                        isomorphic,
                        pred_cal,
                    } => {
                        any_found = true;
                        all_isomorphic &= isomorphic;
                        cals.push(pred_cal);
                        if found.is_none() {
                            found = Some(skeleton);
                        }
                    }
                    LocalReference::Missing(reason) => {
                        all_isomorphic = false;
                        if first_missing.is_none() {
                            first_missing = Some(reason);
                        }
                    }
                    LocalReference::NoLogits => {}
                }
            }
            if let Some(reason) = first_incompatible {
                AgreedReference::Uncompared(reason)
            } else if let Some(skeleton) = found {
                AgreedReference::Found {
                    skeleton,
                    isomorphic: any_found && all_isomorphic,
                    pred_cal: merge_calibration_baselines(cals),
                }
            } else if let Some(reason) = first_missing {
                AgreedReference::Uncompared(reason)
            } else {
                AgreedReference::Uncompared("no rank of the sanitizer computes logits".to_owned())
            }
        })?;
        let (forced_skeleton, isomorphic_predecessor, agreed_pred_cal) = match agreed_forced {
            AgreedReference::Found {
                skeleton,
                isomorphic,
                pred_cal,
            } => (skeleton, isomorphic, pred_cal),
            AgreedReference::Uncompared(reason) => {
                self.publish(peers)?;
                return Ok(Succession::Uncompared(reason));
            }
            AgreedReference::ReadError(reason) => {
                return Err(Failure {
                    reason,
                    poisoned: false,
                    agreed: true,
                    cancelled: false,
                });
            }
        };

        if isomorphic_predecessor {
            if agreed_pred_cal.rows > 0 {
                self.calibration = agreed_pred_cal;
                self.calibrated = true;
            }
            self.publish(peers)?;
            tracing::info!(
                predecessor,
                read_ms = read_began.elapsed().as_millis() as u64,
                "sanitizer skipped redundant cross-epoch GPU replay for isomorphic epoch"
            );
            return Ok(Succession::Judged {
                metrics: Box::new(GateMetrics::default()),
                verdict: Verdict::Admitted,
                reordered: None,
            });
        }

        let read_ms = read_began.elapsed().as_millis() as u64;
        let baseline_outputs = published.as_ref().map(|published| &published.outputs);
        let pred_calibration = published.as_ref().map(|published| published.calibration);

        // A predecessor that speculated otherwise replayed other steps (a verification step of
        // one position more per draft, and so fewer steps), whose reductions run in another
        // order than the target's own steps. The target then replays the predecessor's steps
        // with its own model, so the comparison measures the code alone, as a candidate
        // generation of other speculative options is replayed in its epoch's steps.
        // A reference that states no speculation (one a build before it published) is aligned
        // by step order instead, which refuses steps of another speculation as such.
        let local_speculation = published
            .as_ref()
            .and_then(|published| published.identity.speculative.clone())
            .filter(|theirs| Some(theirs) != self.identity.speculative.as_ref());
        let predecessor_speculation = peers.agree(local_speculation, |parts| {
            parts.into_iter().flatten().next()
        })?;
        if let Some(speculation) = predecessor_speculation {
            return self.judge_in_predecessor_steps(
                predecessor,
                (speculation, &forced_skeleton),
                (baseline_outputs.cloned(), pred_calibration, narrowed_note),
                (tolerance, read_ms),
                peers,
            );
        }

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
            Some(
                run_replay_suites(
                    background,
                    &mut self.ranks,
                    None,
                    &self.plan.full,
                    Some(&forced_skeleton),
                    ReplayRun {
                        phase: "succeed_cross_epoch",
                        verify_poison: true,
                        gpu_budget_fraction: self.gpu_budget_fraction,
                    },
                    peers,
                )
                .map_err(|error| {
                    if peers.cancel_signal().is_cancelled() {
                        Failure::cancelled(format!("{error:#}"))
                    } else {
                        Failure::poisoned(format!(
                            "running cross-epoch sanitizer replay against epoch {predecessor}: \
                             {error:#}"
                        ))
                    }
                })?,
            )
        } else {
            None
        };
        let suite_ms = suite_began.elapsed().as_millis() as u64;

        let tally_began = Instant::now();
        // What each local rank produced on the batch: the forced replay's outputs, or the
        // free-running `golden_full` outputs when they already fed every step alike.
        let (produced, local_poison): (Vec<Option<&SuiteOutputs>>, Vec<Option<PoisonTampering>>) =
            match &forced_results {
                Some(results) => results
                    .iter()
                    .map(|(suite, tampering)| (suite.as_ref(), tampering.clone()))
                    .unzip(),
                None => self
                    .ranks
                    .iter()
                    .map(|rank| (rank.golden_outputs.as_ref(), rank.golden_poison.clone()))
                    .unzip(),
            };
        let candidates: Vec<(bool, Option<&SuiteOutputs>)> = self
            .ranks
            .iter()
            .zip(produced)
            .map(|(rank, produced)| (rank.golden_outputs.is_some(), produced))
            .collect();

        // This host compares its ranks with its own copy of the predecessor's reference; a host
        // the predecessor did not span holds none, and scores nothing.
        let mut tally = tally_against_predecessor(&self.plan.full, baseline_outputs, &candidates);
        for tampering in local_poison {
            tally.record_poison(tampering);
        }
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

        // Mathematically equivalent lazy self-calibration: on a same-layout successor whose
        // logits match predecessor with exact zero divergence (`d_max == 0.0`, `d_mean == 0.0`,
        // `flips == 0`) and all hard gates green, skip the redundant calibration replays and
        // inherit `pred_cal` when publishing this epoch's `HSB1` reference (preserving the
        // baseline for any subsequent cross-layout epoch). Whenever any divergence or layout
        // change exists, run self-calibration on the target and merge `max(prev, target)`
        // without relaxing `tolerance`.
        let exact_zero = merged_tally.is_exact_zero_match(reordered.is_some());
        let (calibration_ms, effective_cal) = if exact_zero {
            if pred_cal.rows > 0 {
                self.calibration = pred_cal;
            }
            (0_u64, self.calibration)
        } else {
            let cal_elapsed = self.ensure_calibrated(peers)?;
            let target_cal = self.calibration;
            // When free-running `golden_full` diverged from predecessor's trajectory (`rerun == true`),
            // `merged_tally` scored `forced_results` (`M_target(B, T_prev)`), while `ensure_calibrated`
            // calibrated `rank.golden_outputs` (`M_target(B, T_target)`) for publishing this epoch's
            // own `GoldenRef`. Calibrate `target` on `forced_results` under `forced_skeleton`
            // (`T_prev`) so cross-epoch judging always includes target's true matched-sample `B/2`
            // variance on the exact scored trajectory `T_prev`.
            let (forced_elapsed, forced_cal) = match forced_results {
                Some(results) => {
                    let forced_full: Vec<Option<SuiteOutputs>> =
                        results.into_iter().map(|(suite, _)| suite).collect();
                    self.calibrate_forced(&forced_full, &forced_skeleton, peers)?
                }
                None => (Duration::ZERO, CalibrationBaseline::default()),
            };
            let merged_cal = merge_calibration_baselines([pred_cal, target_cal, forced_cal]);
            (
                (cal_elapsed + forced_elapsed).as_millis() as u64,
                merged_cal,
            )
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
            calibration_requests = metrics.calibration_requests,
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

/// The candidate generation number of the target's model replaying its predecessor's steps
/// ([`Session::judge_in_predecessor_steps`]): one no update numbers, as an update's
/// generations count up from the epoch's Gen 0.
const PREDECESSOR_STEPS: u64 = u64::MAX;

/// Derives the judged [`GraphOptions`] under which the target's own model replays a predecessor
/// epoch's speculative steps: keeps the target's own package and builtins (`golden`), applies the
/// predecessor's five speculative options (`speculation`), and normalizes synthetic acceptance as
/// every sanitizer replay does ([`super::candidate::judged`]).
pub(super) fn predecessor_replay_options(
    golden: &proto::config::GraphOptions,
    speculation: &Speculation,
) -> proto::config::GraphOptions {
    let mut replay = golden.clone();
    replay.num_speculative_tokens = speculation.drafts;
    replay.rejection_sample_method = speculation.rejection;
    replay.draft_sample_method = speculation.drafting;
    replay.synthetic_acceptance_length = speculation.acceptance_length;
    replay.drafter = speculation.drafter.clone();
    super::candidate::judged(&replay)
}

/// Core session-layer orchestration of [`Session::judge_in_predecessor_steps`]: plans the pinned
/// batch under the predecessor's speculative stride, builds the target model under
/// [`predecessor_replay_options`], runs forced replay, unconditionally releases the temporary
/// candidates regardless of replay outcome, tallies against `reference`, merges calibration, and
/// publishes before returning the gate verdict.
#[allow(clippy::too_many_arguments)]
pub(super) fn judge_in_steps<S, C, Build, Replay, Release, Calibrate, Publish>(
    ctx: &mut S,
    predecessor: u64,
    (golden, batch, shape, page, own_drafts): (
        &proto::config::GraphOptions,
        &super::super::replay::ReplayBatch,
        &ReplayShape,
        u32,
        u32,
    ),
    (speculation, reference, pred_calibration, narrowed_note): (
        &Speculation,
        Option<&SuiteOutputs>,
        Option<CalibrationBaseline>,
        Option<String>,
    ),
    (tolerance, read_ms): (f64, u64),
    peers: &Peers,
    build: Build,
    replay: Replay,
    release: Release,
    calibrate: Calibrate,
    publish: Publish,
) -> std::result::Result<Succession, Failure>
where
    Build: FnOnce(
        &mut S,
        &ReplayPlan,
        &proto::config::GraphOptions,
    ) -> std::result::Result<C, Failure>,
    Replay: FnOnce(
        &mut S,
        &mut C,
        &ReplayPlan,
    )
        -> anyhow::Result<Vec<(bool, Option<SuiteOutputs>, Option<PoisonTampering>)>>,
    Release: FnOnce(&mut S, C) -> std::result::Result<(), Failure>,
    Calibrate: FnOnce(&mut S) -> std::result::Result<(Duration, CalibrationBaseline), Failure>,
    Publish: FnOnce(&mut S) -> std::result::Result<(), Failure>,
{
    let cancel = peers.cancel_signal();
    let step_shape = ReplayShape {
        drafts: speculation.drafts,
        // The serving buckets are those of the epoch's own steps; the predecessor's steps take
        // buckets of their own.
        serving_buckets: Vec::new(),
        ..shape.clone()
    };
    let plan = CalibratedPlan::build(batch, &step_shape, page).map_err(|error| {
        Failure::clean(format!(
            "planning the replay of epoch {predecessor}'s speculative steps: {error:#}"
        ))
    })?;
    let replay_options = predecessor_replay_options(golden, speculation);

    let suite_began = Instant::now();
    let mut built = build(ctx, &plan.full, &replay_options)?;
    let replayed = replay(ctx, &mut built, &plan.full);
    // The target's model in the predecessor's steps is given back whatever the replay did.
    let released = release(ctx, built);
    let results = replayed.map_err(|error| {
        if cancel.is_cancelled() {
            Failure::cancelled(format!("{error:#}"))
        } else {
            Failure::poisoned(format!(
                "replaying epoch {predecessor}'s speculative steps with the target's model: \
                 {error:#}"
            ))
        }
    })?;
    released?;
    let suite_ms = suite_began.elapsed().as_millis() as u64;

    let tally_began = Instant::now();
    let candidates: Vec<(bool, Option<&SuiteOutputs>)> = results
        .iter()
        .map(|(computes_logits, suite, _)| (*computes_logits, suite.as_ref()))
        .collect();
    let mut tally = tally_against_predecessor(&plan.full, reference, &candidates);
    for (_, _, tampering) in &results {
        tally.record_poison(tampering.clone());
    }
    let stepped = format!(
        "the target replayed epoch {predecessor}'s speculative steps ({} drafts, against its \
         own {own_drafts})",
        speculation.drafts
    );
    let note = Some(match narrowed_note {
        Some(narrowed) => format!("{stepped}; {narrowed}"),
        None => stepped,
    });
    let local_pred_cal = pred_calibration.unwrap_or_default();
    let (merged_tally, note, pred_cal) = peers.agree((tally, note, local_pred_cal), |parts| {
        let mut tallies = Vec::with_capacity(parts.len());
        let mut first_note = None;
        let mut cals = Vec::with_capacity(parts.len());
        for (t, n, c) in parts {
            tallies.push(t);
            if first_note.is_none() {
                first_note = n;
            }
            cals.push(c);
        }
        let mut iter = tallies.into_iter();
        let mut merged = iter.next().unwrap_or_default();
        for later in iter {
            merged.merge(later);
        }
        (merged, first_note, merge_calibration_baselines(cals))
    })?;
    let tally_ms = tally_began.elapsed().as_millis() as u64;

    // The steps differ from the epoch's own, so no exact match spares the calibration: the epoch
    // calibrates its own natural noise and takes the larger of the two baselines.
    let (cal_elapsed, own_cal) = calibrate(ctx)?;
    let effective_cal = merge_calibration_baselines([pred_cal, own_cal]);
    let metrics = merged_tally.into_metrics(effective_cal, tolerance);
    publish(ctx)?;
    tracing::info!(
        predecessor,
        read_ms,
        suite_ms,
        tally_ms,
        calibration_ms = cal_elapsed.as_millis() as u64,
        drafts = speculation.drafts,
        own_drafts,
        rows = metrics.rows,
        d_max = metrics.d_max,
        eps_nat_max = metrics.eps_nat_max,
        "sanitizer compared its model in the predecessor's speculative steps against the \
         predecessor's reference"
    );
    let verdict = evaluate_gate(&metrics, tolerance);
    Ok(Succession::Judged {
        metrics: Box::new(metrics),
        verdict,
        reordered: note,
    })
}

/// Derives the [`ReplayShape`] under which a target epoch replays its predecessor's speculative
/// steps: resolves the `(prefill, decode)` model function names from the deployment's runner
/// under `speculation.drafts` (e.g. `"verify"` when `drafts > 0` vs `"decode"` when `drafts == 0`)
/// so speculative models actually execute verification & commit rollback instead of replaying
/// `stride > 1` steps under a non-verifying `"decode"` function.
pub(super) fn resolve_predecessor_step_shape(
    own_shape: &ReplayShape,
    config: &proto::config::EngineConfig,
    replay_options: &proto::config::GraphOptions,
    speculation: &Speculation,
    loaded: Option<(&registry::Module, Option<&registry::Module>)>,
) -> anyhow::Result<ReplayShape> {
    let pred_buckets = crate::process::topology::ranks::graph_buckets_with_modules(
        config,
        &replay_options.cuda_graph,
        speculation.drafts,
        &replay_options.builtins,
        replay_options.package.as_deref(),
        loaded,
    )?;
    let (prefill, decode) = super::session::replay_step_functions(&pred_buckets);
    Ok(ReplayShape {
        drafts: speculation.drafts,
        prefill,
        decode,
        serving_buckets: Vec::new(),
        ..own_shape.clone()
    })
}

impl Session<'_> {
    /// Judges this epoch against its predecessor's published reference when the predecessor
    /// speculated otherwise (`speculation`): the target's own model (`Session::golden`) replays
    /// the pinned batch in the predecessor's steps, a plan of the predecessor's speculation over
    /// the same rows, built beside the epoch's own ranks as a candidate generation is
    /// (`build_remodeled_candidates`) within the sanitizer's memory, teacher-forced onto the
    /// reference's inputs (`forced`), and given back once compared. The tally, the calibration
    /// (the larger of the predecessor's and the epoch's own) and the bounds are those of every
    /// other cross-epoch judgement; the judgement states that the target replayed its
    /// predecessor's speculative steps. The epoch's own Gen 0 reference, under its own options,
    /// is published as it is otherwise.
    fn judge_in_predecessor_steps(
        &mut self,
        predecessor: u64,
        (speculation, forced): (Speculation, &SuiteOutputs),
        (reference, pred_calibration, narrowed_note): (
            Option<SuiteOutputs>,
            Option<CalibrationBaseline>,
            Option<String>,
        ),
        (tolerance, read_ms): (f64, u64),
        peers: &Peers,
    ) -> std::result::Result<Succession, Failure> {
        let sources = Arc::new(
            crate::modules::sources(&self.golden.builtins, self.golden.package.as_deref(), None)
                .map_err(|error| Failure::clean(format!("reading kernel sources: {error}")))?,
        );
        let own_drafts = self
            .identity
            .speculative
            .as_ref()
            .map_or(0, |own| own.drafts);
        let golden = self.golden.clone();
        let batch = self.plan.batch.clone();
        let page = self.page;
        let replay_options = predecessor_replay_options(&golden, &speculation);
        let shape = resolve_predecessor_step_shape(
            &self.shape,
            self.ranks[0].model_runner.engine_config(),
            &replay_options,
            &speculation,
            None,
        )
        .map_err(|error| {
            Failure::clean(format!(
                "planning epoch {predecessor}'s speculative step functions: {error:#}"
            ))
        })?;

        judge_in_steps(
            self,
            predecessor,
            (&golden, &batch, &shape, page, own_drafts),
            (
                &speculation,
                reference.as_ref(),
                pred_calibration,
                narrowed_note,
            ),
            (tolerance, read_ms),
            peers,
            |session, plan, replay_options| {
                let required_pages = needs_wider_pages(&plan.pages, &session.plan.full.pages)
                    .then_some(plan.pages.as_slice());
                build_remodeled_candidates(
                    session.background,
                    &mut session.ranks,
                    &session.compiler,
                    (&plan.buckets, required_pages),
                    (PREDECESSOR_STEPS, &sources, replay_options),
                    peers,
                )
            },
            |session, candidates: &mut Vec<super::candidate::Candidate>, plan| {
                let forced_per_rank: Vec<Option<SuiteOutputs>> = session
                    .ranks
                    .iter()
                    .map(|rank| rank.golden_outputs.is_some().then(|| forced.clone()))
                    .collect();
                let results = run_replay_suites_with_forced(
                    session.background,
                    &mut session.ranks,
                    Some(candidates.as_mut_slice()),
                    plan,
                    &forced_per_rank,
                    ReplayRun {
                        phase: "succeed_predecessor_steps",
                        verify_poison: true,
                        gpu_budget_fraction: session.gpu_budget_fraction,
                    },
                    peers,
                )?;
                Ok(session
                    .ranks
                    .iter()
                    .zip(results)
                    .map(|(rank, (suite, tampering))| {
                        (rank.golden_outputs.is_some(), suite, tampering)
                    })
                    .collect())
            },
            |session, candidates| {
                release_candidates(
                    session.background,
                    &session.ranks,
                    &session.compiler,
                    candidates,
                    true,
                    "release_predecessor_steps",
                )
            },
            |session| {
                let elapsed = session.ensure_calibrated(peers)?;
                Ok((elapsed, session.calibration))
            },
            |session| session.publish(peers),
        )
    }
}

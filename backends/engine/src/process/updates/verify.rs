//! Candidate generation verification against the colocated sanitizer and serving controllers.

use std::collections::BTreeMap;
use std::sync::Arc;

use anyhow::{Result, bail};

use super::controllers;
use super::generation;
use crate::batch::Numerics;
use crate::process::sanitizer;

/// Verifies generation `generation` of graph options `options` in the engine's shadow
/// `sandbox` before the engine prepares it: the sandbox runs its probe suite with the generation
/// within `bound` and judges it under `config`'s bounds (`worker_config.shadow`); a generation it
/// passes is then judged by the controllers of the serving generation's packages, which read the
/// sandbox's metrics as series (the kept side judges the candidate), and its `Model::forward`
/// probe compares the tokens each side chose. Nothing to verify for a generation of the serving
/// options (other probes alone), nor on a peer, whose ranks the scheduler node's sandbox
/// verifies through the member the peer holds. Returns what of the generation went unverified,
/// with the reason: the whole generation for an engine that runs no sandbox (its weights are no
/// checkpoint's, or it computes on no device), which the `Prepared` report states, and the opens
/// of a model the sandbox took to verify it. The sandbox takes the room a refused raise of its
/// storage lacks from the serving epoch's own KV cache through `room`.
///
/// # Errors
///
/// A sandbox that does not start, a candidate it refuses (naming the bounds it failed, the step
/// whose logits differed most and the operator that differed most), faults on or does not
/// compute within its bounds, or one a controller answers the kept side's options for.
pub(super) fn verify(
    verifier: &Verifier,
    (generation, options): (u64, Option<&generation::Options>),
    (replay_batches, room): (
        Vec<proto::replay::ReplayBatch>,
        Option<crate::storage::client::RoomMaker>,
    ),
    (serving, config): (&proto::config::GraphOptions, &proto::config::EngineConfig),
    (probing, store, egress): (
        Option<&crate::probes::Probing>,
        &Arc<crate::stats::Store>,
        &Arc<dyn registry::Egress>,
    ),
) -> Result<Verification> {
    let Some(options) = options else {
        return Ok(Verification::default());
    };
    let sandbox = match verifier {
        Verifier::SchedulerNode => return Ok(Verification::default()),
        Verifier::Here(sandbox) => sandbox.as_ref(),
    };
    let Some(sanitizer) = sandbox else {
        return Ok(Verification {
            uncompared: vec![format!(
                "generation {generation}: the engine runs no sanitizer to verify it in"
            )],
            ..Verification::default()
        });
    };
    if !config.sanitizer.enabled {
        return Ok(Verification {
            uncompared: vec![format!(
                "generation {generation}: sanitizer disabled (`sanitizer_config.enabled = false`)"
            )],
            ..Verification::default()
        });
    }
    let outcome = sanitizer.verify(generation, options.stated.clone(), replay_batches, room)?;
    let metrics = &outcome.metrics;
    let (worst_step, step_difference) = metrics
        .worst_step
        .as_ref()
        .map_or(("", 0.0), |(_, label, difference)| {
            (label.as_str(), *difference)
        });
    let operator = outcome.operator.as_ref();
    tracing::info!(
        generation,
        verdict = ?outcome.verdict,
        d_max = metrics.d_max,
        d_mean = metrics.d_mean,
        eps_nat_max = metrics.eps_nat_max,
        eps_nat_mean = metrics.eps_nat_mean,
        max_bound = metrics.max_bound,
        mean_bound = metrics.mean_bound,
        calibration = metrics.calibration().as_deref().unwrap_or("no bound calibrated"),
        poison_tampered_bytes = metrics.poison_tampered_bytes,
        non_finite_rows = metrics.non_finite_rows,
        l_inf = metrics.l_inf,
        l1_mean = metrics.l1_mean,
        rows = metrics.rows,
        flips = metrics.flips,
        draft_mismatches = metrics.draft_mismatches,
        worst_step,
        step_difference,
        operator_calls = operator.map(|check| check.calls),
        operator_max_diff = operator.map(|check| check.largest),
        worst_operator = operator.and_then(|check| check.worst.as_deref()),
        operator_refused = operator.and_then(|check| check.refused.as_deref()),
        forward_ms = outcome.forward_ms,
        "the sanitizer evaluated the candidate generation on real ReplayBuffer traffic"
    );
    agreement(probing, &outcome);

    if let sanitizer::Verdict::Refused(reason) = &outcome.verdict {
        metrics.log_refusal_diagnostics(&format!("candidate generation {generation}"));
        sanitizer.discard(generation);
        let operator = match operator {
            Some(check) => match (&check.refused, &check.worst) {
                (Some(refused), _) => format!(
                    "; offline per-operator diagnostic of {:?} on step {} was refused: {refused}",
                    check.changed, check.step
                ),
                (None, Some(worst)) => format!(
                    "; offline diagnostic: operator {worst} differed most on step {}, by {} over \
                     {} calls",
                    check.step, check.largest, check.calls
                ),
                (None, None) => String::new(),
            },
            None => String::new(),
        };
        bail!(
            "the sanitizer refused generation {generation}: {reason}; replay step {worst_step} \
             differed most, by {step_difference} (d_max={}, max_bound={}, d_mean={}, \
             mean_bound={}, eps_nat_max={}, eps_nat_mean={}, poison_tampered_bytes={}, \
             non_finite_rows={}){}{operator}",
            metrics.d_max,
            metrics.max_bound,
            metrics.d_mean,
            metrics.mean_bound,
            metrics.eps_nat_max,
            metrics.eps_nat_mean,
            metrics.poison_tampered_bytes,
            metrics.non_finite_rows,
            calibration_clause(metrics)
        );
    }
    if let Err(error) = judge(serving, config, &outcome, store, egress) {
        sanitizer.discard(generation);
        return Err(error);
    }
    Ok(Verification {
        admitted: matches!(outcome.verdict, sanitizer::Verdict::Admitted),
        uncompared: Vec::new(),
        opens: outcome.opens,
        calibration: calibration_sample(metrics),
    })
}

/// The sample the bounds of a verdict with `metrics` were calibrated on, as a `Prepared` or
/// `Parked` report states it (`calibration_rows`, `calibration_placements`); `None` when no
/// calibration ran.
pub(crate) fn calibration_sample(metrics: &sanitizer::GateMetrics) -> Option<CalibrationSample> {
    (metrics.calibration_requests > 0).then_some(CalibrationSample {
        rows: metrics.calibration_requests as u64,
        placements: metrics.calibration_placements as u64,
    })
}

/// The sample the sanitizer calibrated the bounds it admitted a candidate under on
/// (`proto::replay::calibration_statement`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CalibrationSample {
    /// The distinct real rows (real requests) of the widest batch the calibration split.
    pub(crate) rows: u64,
    /// The rows that batch replayed once its real rows were placed to the width the
    /// calibration is designed for: a real row placed at several positions counts once for each.
    pub(crate) placements: u64,
}

/// The clause a refusal appends to state the rows its bounds were calibrated on
/// ([`sanitizer::GateMetrics::calibration`]); empty when no calibration ran.
fn calibration_clause(metrics: &sanitizer::GateMetrics) -> String {
    metrics
        .calibration()
        .map_or_else(String::new, |calibration| format!("; {calibration}"))
}

/// Resolves the effective [`Numerics`] of a prepared generation.
///
/// When a same-epoch kernel update leaves graph options, KV layout, and the independent drafter
/// weight identity unchanged (`!reshapes && drafter_unchanged`) and the `Sanitizer` actually ran
/// and explicitly admitted numerical equivalence (`admitted && uncompared.is_empty()`), the
/// candidate inherits `serving_numerics` so `Numerics::trial(kept, next) == kept` and neither
/// `Switch` nor `Commit` triggers `Input::Replace` preemptive KV recomputation. Unverified
/// generations, drafter swaps, and reshaped graph options retain `candidate_numerics` for strict
/// trial and prefix-cache isolation.
pub(super) fn effective_generation_numerics(
    serving_numerics: Numerics,
    candidate_numerics: Numerics,
    admitted: bool,
    uncompared: &[String],
    drafter_unchanged: bool,
    reshapes: bool,
) -> Numerics {
    if admitted && uncompared.is_empty() && drafter_unchanged && !reshapes {
        serving_numerics
    } else {
        candidate_numerics
    }
}

/// Where an engine's generations are verified ([`verify`]).
pub(super) enum Verifier {
    /// In the engine's own sanitizer: the scheduler node's, which holds every rank of the engine
    /// through its members on the peers' hosts; `None` for an engine that runs none
    /// ([`sanitizer::Sanitizer::supported`]).
    Here(Option<Arc<sanitizer::Sanitizer>>),
    /// By the scheduler node: this engine is a peer.
    SchedulerNode,
}

/// What [`verify`] found of a generation the shadow sandbox did not refuse.
#[derive(Default)]
pub(super) struct Verification {
    /// Whether the sanitizer actually ran and explicitly returned [`sanitizer::Verdict::Admitted`].
    pub(super) admitted: bool,
    /// What of the generation went unverified, each with the reason; empty when the sandbox
    /// verified it, or it had nothing to verify.
    pub(super) uncompared: Vec<String>,
    /// How many times the sanitizer opened a model to verify the generation
    /// ([`sanitizer::VerifyOutcome::opens`]).
    pub(super) opens: u64,
    /// The sample the sanitizer calibrated the bounds it admitted the generation under on
    /// ([`calibration_sample`]); `None` when it calibrated none.
    pub(super) calibration: Option<CalibrationSample>,
}

/// Formats a cross-epoch sanitizer refusal identically for both overlapped (`start::start`) and
/// post-start (`EpochLoop::succeeded`) epoch update verification paths.
pub(crate) fn format_succession_refusal(
    predecessor: u64,
    metrics: &sanitizer::GateMetrics,
    reason: &str,
    reordered: Option<&str>,
) -> String {
    let (worst_step, step_difference) = metrics
        .worst_step
        .as_ref()
        .map_or(("", 0.0), |(_, label, difference)| {
            (label.as_str(), *difference)
        });
    let layouts = reordered.map_or_else(String::new, |reordered| format!("; {reordered}"));
    format!(
        "the sanitizer refused the epoch update's target against epoch {predecessor}: \
         {reason}; replay step {worst_step} differed most, by {step_difference} \
         (d_max={}, max_bound={}, d_mean={}, mean_bound={}, eps_nat_max={}, \
         eps_nat_mean={}, poison_tampered_bytes={}, non_finite_rows={}){}{layouts}",
        metrics.d_max,
        metrics.max_bound,
        metrics.d_mean,
        metrics.mean_bound,
        metrics.eps_nat_max,
        metrics.eps_nat_mean,
        metrics.poison_tampered_bytes,
        metrics.non_finite_rows,
        calibration_clause(metrics)
    )
}

/// Judges a generation the sanitizer passed by the controllers the serving generation's
/// packages of `serving` register, asked as the update prepares with the sanitizer's metrics of
/// `outcome` lent as the series `comparison.*` ([`COMPARISON_SERIES`]): one that answers the
/// kept side's options abandons the generation.
///
/// # Errors
///
/// A module that does not build, a controller runtime that does not open, or a controller that
/// keeps the kept side.
fn judge(
    serving: &proto::config::GraphOptions,
    config: &proto::config::EngineConfig,
    outcome: &sanitizer::VerifyOutcome,
    store: &Arc<crate::stats::Store>,
    egress: &Arc<dyn registry::Egress>,
) -> Result<()> {
    let built = crate::package::module(&serving.builtins)
        .map_err(|error| anyhow::anyhow!("building builtins for controller: {error}"))?;
    let package = serving
        .package
        .as_deref()
        .map(crate::package::module)
        .transpose()
        .map_err(|error| anyhow::anyhow!("building package for controller: {error}"))?;
    let mut host =
        controllers::ControllerHost::open_with(&built, package.as_ref(), store, Arc::clone(egress))
            .map_err(anyhow::Error::msg)?;
    let target = controllers::engine_options(config);
    let mut kept = target.clone();
    kept.extra
        .insert("trial.side".to_owned(), "kept".to_owned());
    let series: BTreeMap<String, controllers::SeriesReadings> = comparison_series(outcome)
        .into_iter()
        .map(|(name, value)| {
            (
                name.to_owned(),
                controllers::SeriesReadings::from_samples(&[value]),
            )
        })
        .collect();
    // The readings are lent as observed now: the phase the controllers judge begins and is
    // read at this instant of the base's clock.
    let now_ns = registry::clock::now();
    let context = controllers::ControllerContext {
        trial: Some(hlse::controller::Trial {
            kept: kept.clone(),
            since: hlse::time::Instant::from_nanos(now_ns),
            phase: hlse::controller::TrialPhase::Preparing,
            requests_ended: 0,
            requests_failed: 0,
        }),
        now_ns,
        series,
        ..controllers::ControllerContext::default()
    };
    // Any controller that answers the kept side's options abandons the generation.
    let tuned = host.tune(&target, context, controllers::Asked::Every);
    if let Some(name) = tuned.keeping(&kept) {
        bail!(
            "controller `{name}` abandoned preparation: comparison.max_relative_diff={}",
            outcome.metrics.l_inf
        );
    }
    Ok(())
}

/// The series a preparation's controllers read of the sanitizer's outcome, by name.
const COMPARISON_SERIES: [&str; 8] = [
    "comparison.max_relative_diff",
    "comparison.js_mean",
    "comparison.js_max",
    "comparison.l1_mean",
    "comparison.eps_nat_mean",
    "comparison.eps_nat_max",
    "comparison.max_op_diff",
    "comparison.draft_mismatches",
];

/// The readings of [`COMPARISON_SERIES`] in `outcome`, in order; `comparison.max_op_diff` is
/// zero when no post-rejection offline per-operator diagnostic ran.
fn comparison_series(outcome: &sanitizer::VerifyOutcome) -> [(&'static str, f64); 8] {
    let metrics = &outcome.metrics;
    let values = [
        metrics.l_inf,
        metrics.d_mean,
        metrics.d_max,
        metrics.l1_mean,
        metrics.eps_nat_mean,
        metrics.eps_nat_max,
        outcome.operator.as_ref().map_or(0.0, |check| check.largest),
        metrics.draft_mismatches as f64,
    ];
    std::array::from_fn(|index| (COMPARISON_SERIES[index], values[index]))
}

/// Closes a `Model::forward` probe span of each side of a verified generation, when a probe
/// attaches to it: the tokens the candidate chose at each probe row, with the reference the
/// serving generation chose, which the probe compares (`agreement`).
fn agreement(probing: Option<&crate::probes::Probing>, outcome: &sanitizer::VerifyOutcome) {
    const MODEL_FORWARD: &str = "Model::forward";
    let Some(probing) = probing else {
        return;
    };
    if !probing.attached(MODEL_FORWARD) {
        return;
    }
    let end = registry::clock::now();
    let start = end.saturating_sub(outcome.forward_ms.saturating_mul(1_000_000));
    let function = || hlse::probe::Function::new(MODEL_FORWARD, false);

    let mut reference = registry::Closed::new(function(), start, end, 0);
    reference.tokens = outcome.baseline_chosen.clone();
    reference.candidates = outcome.baseline_candidates.clone();
    let mut candidate = registry::Closed::new(function(), start, end, 0);
    candidate.tokens = outcome.chosen.clone();
    candidate.candidates = outcome.candidates.clone();
    candidate.reference = Some(Box::new(reference));
    probing.close(candidate);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn distinct_numerics(tag: &str) -> Numerics {
        let build = builder::Build::new(tag, "sm_100a", "NVIDIA GB200");
        let kernels = BTreeMap::new();
        Numerics::with_drafter(&build, ("slice", &kernels), None, None)
    }

    #[test]
    fn sanitizer_admitted_same_drafter_kernel_update_inherits_serving_numerics() {
        let serving = distinct_numerics("serving");
        let candidate = distinct_numerics("candidate");
        assert_ne!(serving, candidate);

        // Sanitizer explicitly admitted, empty uncompared, same drafter, no reshape: inherits
        // `serving` so `Numerics::trial(serving, effective) == serving` (zero `Input::Replace`).
        let effective = effective_generation_numerics(serving, candidate, true, &[], true, false);
        assert_eq!(effective, serving);
        assert_eq!(Numerics::trial(serving, effective), serving);

        // Unverified (sanitizer disabled/skipped) keeps strict isolation.
        let unverified = effective_generation_numerics(serving, candidate, false, &[], true, false);
        assert_eq!(unverified, candidate);
        assert_ne!(Numerics::trial(serving, unverified), serving);

        // Any non-empty `uncompared` reason keeps strict isolation.
        let skipped = effective_generation_numerics(
            serving,
            candidate,
            true,
            &["generation 2: skipped".to_owned()],
            true,
            false,
        );
        assert_eq!(skipped, candidate);

        // Independent drafter change keeps strict isolation even if admitted.
        let new_drafter =
            effective_generation_numerics(serving, candidate, true, &[], false, false);
        assert_eq!(new_drafter, candidate);
        assert_ne!(Numerics::trial(serving, new_drafter), serving);

        // Reshaped graph options / layout keeps strict isolation even if admitted.
        let reshaped = effective_generation_numerics(serving, candidate, true, &[], true, true);
        assert_eq!(reshaped, candidate);
        assert_ne!(Numerics::trial(serving, reshaped), serving);
    }
}

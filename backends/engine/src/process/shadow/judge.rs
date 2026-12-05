//! How a candidate's probe outputs are compared with the baseline's and judged under the
//! engine's bounds: the per-row distribution metrics ([`ProbeMetrics`]), the per-operator
//! comparison of a diverging step ([`OperatorCheck`]), and the verdict ([`judge`]).

use std::collections::BTreeSet;

use proto::config::ShadowBounds;
use serde::{Deserialize, Serialize};

use super::probes::{ProbePlan, SuiteOutputs};

/// The most likely tokens of each probe row a `Model::forward` probe compares.
const AGREEMENT_TOP: usize = 5;

/// How a candidate's probe steps compare with the baseline's, over every logits row of every
/// step and every rank that computes logits ([`Tally`]). The distributions are the
/// softmax of each row's logits; a row's choice is its most likely token.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct ProbeMetrics {
    /// The largest difference of any logit from the baseline's, over the baseline step's largest
    /// magnitude: `NaN` when a logit is not finite or the suites differ in their steps.
    pub(crate) l_inf: f64,
    /// The mean and largest Jensen–Shannon divergence of a row's distributions, in nats.
    pub(crate) js_mean: f64,
    pub(crate) js_max: f64,
    /// The mean L1 distance of a row's distributions.
    pub(crate) l1_mean: f64,
    /// The median, 95th percentile and largest change of the log-probability of the baseline's
    /// choice.
    pub(crate) top1_dlogp_p50: f64,
    pub(crate) top1_dlogp_p95: f64,
    pub(crate) top1_dlogp_max: f64,
    /// The share of rows whose choice is the baseline's or a near tie with it.
    pub(crate) near_tie_pass: f64,
    /// The rows compared, and those whose choice differs from the baseline's.
    pub(crate) rows: usize,
    pub(crate) flips: usize,
    /// The draft tokens the proposer wrote otherwise than the baseline's after a step, on steps
    /// that chose every token alike. The next verification of the slot reads the baseline's
    /// drafts all the same ([`super::worker::run_steps`]), so a proposer's difference is counted here and never
    /// reaches the logits compared.
    pub(crate) draft_mismatches: usize,
    /// The logits rows of slots that continued from another length than the baseline's after a
    /// verification: one that chose a draft's position otherwise (a near tie the judgement
    /// counts among `flips` at that verification's row) commits other drafts, so the slot's
    /// later rows attend at other positions and compare with none of the baseline's. They are
    /// left out of every metric above.
    pub(crate) diverged_rows: usize,
    /// The step whose logits differed most, `(index, label, difference)`.
    pub(crate) worst_step: Option<(usize, String, f64)>,
}

/// One logits row's comparison ([`row_metrics`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct RowMetrics {
    pub(super) js: f64,
    pub(super) l1: f64,
    pub(super) top1_dlogp: f64,
    pub(super) flipped: bool,
    pub(super) near_tie: bool,
}

/// The comparison of `next`, a candidate's logits row, with `kept`, the baseline's, of the same
/// length: their softmax distributions' Jensen–Shannon divergence and L1 distance, the change of
/// the log-probability of the baseline's choice, and whether the candidate chose otherwise and,
/// if so, whether at a near tie: each side's choice among the other's [`AGREEMENT_TOP`] most
/// likely tokens, and its log-probability within `near_tie` nats of the other's on both sides.
/// `None` when either row holds a value that is not finite.
pub(super) fn row_metrics(kept: &[f32], next: &[f32], near_tie: f64) -> Option<RowMetrics> {
    let log_softmax = |row: &[f32]| -> Option<Vec<f64>> {
        let largest = row
            .iter()
            .map(|&value| f64::from(value))
            .try_fold(f64::NEG_INFINITY, |held, value| {
                value.is_finite().then(|| held.max(value))
            })?;
        let sum: f64 = row
            .iter()
            .map(|&value| (f64::from(value) - largest).exp())
            .sum();
        let offset = largest + sum.ln();
        Some(row.iter().map(|&value| f64::from(value) - offset).collect())
    };
    let (lp, lq) = (log_softmax(kept)?, log_softmax(next)?);

    let (mut js, mut l1) = (0.0_f64, 0.0_f64);
    for (&a, &b) in lp.iter().zip(&lq) {
        let (p, q) = (a.exp(), b.exp());
        let m = 0.5 * (p + q);
        if m > 0.0 {
            let lm = m.ln();
            if p > 0.0 {
                js += 0.5 * p * (a - lm);
            }
            if q > 0.0 {
                js += 0.5 * q * (b - lm);
            }
        }
        l1 += (p - q).abs();
    }

    let argmax = |row: &[f64]| {
        row.iter()
            .enumerate()
            .fold((0, f64::NEG_INFINITY), |held, (index, &value)| {
                if value > held.1 { (index, value) } else { held }
            })
            .0
    };
    let (chose, chooses) = (argmax(&lp), argmax(&lq));
    let flipped = chose != chooses;
    let near_tie = !flipped || {
        let among =
            |row: &[f32], token: usize| top_tokens(row, AGREEMENT_TOP).contains(&(token as u32));
        among(next, chose)
            && among(kept, chooses)
            && lp[chose] - lp[chooses] <= near_tie
            && lq[chooses] - lq[chose] <= near_tie
    };
    Some(RowMetrics {
        js: js.max(0.0),
        l1,
        top1_dlogp: (lq[chose] - lp[chose]).abs(),
        flipped,
        near_tie,
    })
}

/// The per-row comparisons of a candidate's probe steps with the baseline's on some of the ranks
/// that compute logits ([`Tally::of`]), which [`Tally::metrics`] reduces to [`ProbeMetrics`]. A
/// sandbox whose ranks span several hosts tallies each host's ranks in its own process and merges
/// the tallies in rank order ([`Tally::merge`]) before reducing them, so its metrics are the ones a
/// single process holding every rank would compute: the rows keep their order, and the step that
/// differed most is chosen by the same rule.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct Tally {
    /// [`ProbeMetrics::l_inf`] over the ranks tallied.
    l_inf: f64,
    /// [`ProbeMetrics::worst_step`] over the ranks tallied: the first step whose difference is not
    /// a number, else the first step of the largest difference.
    worst_step: Option<(usize, String, f64)>,
    /// Each compared row's Jensen–Shannon divergence, L1 distance and change of the
    /// log-probability of the baseline's choice, in rank, step and row order.
    js: Vec<f64>,
    l1: Vec<f64>,
    dlogp: Vec<f64>,
    /// The compared rows that chose otherwise than the baseline, and those that chose alike or at
    /// a near tie.
    flips: usize,
    near: usize,
    /// [`ProbeMetrics::draft_mismatches`] and [`ProbeMetrics::diverged_rows`] over the ranks
    /// tallied.
    draft_mismatches: usize,
    diverged_rows: usize,
}

impl Tally {
    /// The comparisons of `outputs`, a candidate's suites on some ranks, against `baselines`, the
    /// same ranks' baseline suites, of `plan`'s steps, with `near_tie` the near-tie bound in nats.
    pub(super) fn of(
        plan: &ProbePlan,
        baselines: &[Option<&SuiteOutputs>],
        outputs: &[Option<SuiteOutputs>],
        near_tie: f64,
    ) -> Self {
        let mut tally = Self::default();

        for (baseline, outputs) in baselines.iter().zip(outputs) {
            let (Some(baseline), Some(outputs)) = (baseline, outputs) else {
                continue;
            };
            if baseline.steps.len() != outputs.steps.len() {
                tally.l_inf = f64::NAN;
                tally.note_step((0, "the suite".into(), f64::NAN));
                continue;
            }
            // The slots whose length departed from the baseline's after a step before.
            let mut diverged = BTreeSet::new();
            for (index, (kept, next)) in baseline.steps.iter().zip(&outputs.steps).enumerate() {
                let label = plan.steps.get(index).map_or("", |step| step.label.as_str());
                if next.logits.len() != kept.logits.len() {
                    tally.l_inf = f64::NAN;
                    tally.note_step((index, label.to_owned(), f64::NAN));
                    continue;
                }
                let width = kept.logits.len() / kept.rows.max(1);
                if width == 0 {
                    continue;
                }

                // The rows of slots that still follow the baseline's, and the slot of each.
                let slots = plan.steps.get(index).map_or_else(Vec::new, |step| {
                    step.logits_slots(&plan.buckets[step.bucket])
                });
                let compared =
                    |row: usize| slots.get(row).is_none_or(|slot| !diverged.contains(slot));
                let rows: Vec<usize> = (0..kept.rows).filter(|&row| compared(row)).collect();
                tally.diverged_rows += kept.rows - rows.len();
                let gather = |logits: &[f32]| -> Vec<f32> {
                    rows.iter()
                        .flat_map(|&row| &logits[row * width..(row + 1) * width])
                        .copied()
                        .collect()
                };
                let (kept_logits, next_logits) = (gather(&kept.logits), gather(&next.logits));

                let difference = relative_diff(&kept_logits, &next_logits);
                tally.l_inf = combine(tally.l_inf, difference);
                tally.note_step((index, label.to_owned(), difference));

                for (kept_row, next_row) in kept_logits
                    .chunks_exact(width)
                    .zip(next_logits.chunks_exact(width))
                {
                    let Some(row) = row_metrics(kept_row, next_row, near_tie) else {
                        tally.l_inf = f64::NAN;
                        continue;
                    };
                    tally.js.push(row.js);
                    tally.l1.push(row.l1);
                    tally.dlogp.push(row.top1_dlogp);
                    tally.flips += usize::from(row.flipped);
                    tally.near += usize::from(row.near_tie);
                }

                // A slot's next inputs past the first are the drafts its proposer wrote, counted
                // on a step whose compared rows chose every token alike.
                let step_slots = plan
                    .steps
                    .get(index)
                    .map_or(&[][..], |step| &step.columns.slots[..]);
                let alike = rows
                    .iter()
                    .all(|&row| kept.chosen.get(row) == next.chosen.get(row));
                if alike {
                    tally.draft_mismatches += step_slots
                        .iter()
                        .zip(kept.futures.iter().zip(&next.futures))
                        .filter(|(slot, _)| !diverged.contains(&(**slot as u32)))
                        .map(|(_, (kept, next))| {
                            kept.iter()
                                .zip(next)
                                .skip(1)
                                .filter(|(kept, next)| kept != next)
                                .count()
                        })
                        .sum::<usize>();
                }

                // A slot whose verification committed other drafts than the baseline's
                // continues from another length.
                for (slot, (kept, next)) in step_slots
                    .iter()
                    .zip(kept.lengths.iter().zip(&next.lengths))
                {
                    if kept != next {
                        diverged.insert(*slot as u32);
                    }
                }
            }
        }
        tally
    }

    /// Takes `step`, a step's difference, as the worst step when it differs more than the one
    /// held: a difference that is not a number is worse than any number, and the first such step
    /// is kept; among numbers, the first of the largest is kept.
    fn note_step(&mut self, step: (usize, String, f64)) {
        let worse = match &self.worst_step {
            None => true,
            Some((_, _, held)) if held.is_nan() => false,
            Some((_, _, held)) => step.2.is_nan() || step.2 > *held,
        };
        if worse {
            self.worst_step = Some(step);
        }
    }

    /// Appends `later`, the tally of the ranks after this tally's, as if one tally had gone over
    /// both in rank order.
    pub(super) fn merge(&mut self, later: Self) {
        self.l_inf = combine(self.l_inf, later.l_inf);
        if let Some(step) = later.worst_step {
            self.note_step(step);
        }
        self.js.extend(later.js);
        self.l1.extend(later.l1);
        self.dlogp.extend(later.dlogp);
        self.flips += later.flips;
        self.near += later.near;
        self.draft_mismatches += later.draft_mismatches;
        self.diverged_rows += later.diverged_rows;
    }

    /// The metrics of the rows tallied: their means, largest values and percentiles. With no row
    /// compared, every row chose alike.
    pub(super) fn metrics(mut self) -> ProbeMetrics {
        let mut metrics = ProbeMetrics {
            l_inf: self.l_inf,
            rows: self.js.len(),
            flips: self.flips,
            draft_mismatches: self.draft_mismatches,
            diverged_rows: self.diverged_rows,
            worst_step: self.worst_step,
            ..ProbeMetrics::default()
        };
        if metrics.rows == 0 {
            metrics.near_tie_pass = 1.0;
            return metrics;
        }

        let count = metrics.rows as f64;
        metrics.js_mean = self.js.iter().sum::<f64>() / count;
        metrics.js_max = self.js.iter().copied().fold(0.0, f64::max);
        metrics.l1_mean = self.l1.iter().sum::<f64>() / count;
        self.dlogp.sort_by(f64::total_cmp);
        let dlogp = &self.dlogp;
        let at = |share: f64| dlogp[((dlogp.len() - 1) as f64 * share).ceil() as usize];
        metrics.top1_dlogp_p50 = at(0.5);
        metrics.top1_dlogp_p95 = at(0.95);
        metrics.top1_dlogp_max = dlogp[dlogp.len() - 1];
        metrics.near_tie_pass = self.near as f64 / count;
        metrics
    }
}

/// What a per-operator comparison of a candidate's changed functions found, on the probe step
/// whose logits differed most ([`super::worker::Session::compare_operators`]): its calls, the largest
/// difference among them and the function that differed most; or why it could not run.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct OperatorCheck {
    pub(crate) step: String,
    pub(crate) changed: Vec<String>,
    pub(crate) calls: usize,
    pub(crate) largest: f64,
    pub(crate) worst: Option<String>,
    pub(crate) refused: Option<String>,
}

/// The sandbox's verdict on a candidate ([`judge`]).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) enum Verdict {
    /// Its logits lie within the strict bound.
    Strict,
    /// Its logits lie past the strict bound and within the ceiling, its distributions and its
    /// operators within theirs.
    Distribution,
    /// Refused, with the bounds it failed.
    Refused(String),
}

/// A verdict, and whether a refusal is marginal: only past the logit ceiling or the operator
/// bound, by at most a quarter, with every distribution bound met, which a clean re-run of the
/// suite may settle the other way when the device's accumulation order is not deterministic.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Judgement {
    pub(super) verdict: Verdict,
    pub(super) marginal: bool,
}

/// The factor past the logit ceiling or the operator bound within which a refusal with sound
/// distributions is marginal ([`Judgement::marginal`]).
const MARGINAL: f64 = 1.25;

/// Judges `metrics` and `operator` under `bounds` (`worker_config.shadow`): a logit that is not
/// finite refuses at once; a largest relative logit difference within the strict bound passes;
/// one within the ceiling passes only when every distribution bound holds, every differing
/// choice is a near tie and the per-operator comparison passes. The per-operator comparison is
/// required of a candidate of the serving modules with other kernel sources (`kernels_only`),
/// where every changed call has a reference; for a candidate of other modules it gates only when
/// it ran.
pub(super) fn judge(
    metrics: &ProbeMetrics,
    operator: Option<&OperatorCheck>,
    bounds: &ShadowBounds,
    kernels_only: bool,
) -> Judgement {
    if !metrics.l_inf.is_finite() {
        return Judgement {
            verdict: Verdict::Refused(
                "a probe logit is not finite, or the suites differ in their steps".into(),
            ),
            marginal: false,
        };
    }
    if metrics.l_inf <= bounds.strict_tolerance {
        return Judgement {
            verdict: Verdict::Strict,
            marginal: false,
        };
    }

    let mut failed = Vec::new();
    let mut marginal = true;
    if metrics.l_inf > bounds.logit_ceiling {
        failed.push(format!(
            "relative logit difference {:.4} past the ceiling {}",
            metrics.l_inf, bounds.logit_ceiling
        ));
        marginal &= metrics.l_inf <= bounds.logit_ceiling * MARGINAL;
    }
    let distribution = [
        ("js_max", metrics.js_max, bounds.js_max),
        ("l1_mean", metrics.l1_mean, bounds.l1_mean),
        (
            "top1_dlogp_p95",
            metrics.top1_dlogp_p95,
            bounds.top1_dlogp_p95,
        ),
    ];
    for (name, value, bound) in distribution {
        // A value that is not a number is past every bound.
        if value.is_nan() || value > bound {
            failed.push(format!("{name} {value:.5} past {bound}"));
            marginal = false;
        }
    }
    if metrics.near_tie_pass < 1.0 {
        let departed = ((1.0 - metrics.near_tie_pass) * metrics.rows as f64).round() as usize;
        failed.push(format!(
            "{departed} of {} rows chose otherwise beyond a near tie of {} nats",
            metrics.rows, bounds.near_tie
        ));
        marginal = false;
    }
    match operator {
        Some(OperatorCheck {
            refused: Some(reason),
            ..
        }) if kernels_only => {
            failed.push(format!("the per-operator comparison was refused: {reason}"));
            marginal = false;
        }
        Some(check)
            if check.refused.is_none()
                && (check.largest.is_nan() || check.largest > bounds.operator_tolerance) =>
        {
            failed.push(format!(
                "operator {} differs by {:.4} past {}",
                check.worst.as_deref().unwrap_or("unknown"),
                check.largest,
                bounds.operator_tolerance
            ));
            marginal &= check.largest <= bounds.operator_tolerance * MARGINAL;
        }
        None if kernels_only => {
            failed.push("no per-operator comparison of the changed functions ran".into());
            marginal = false;
        }
        _ => {}
    }

    match failed.is_empty() {
        true => Judgement {
            verdict: Verdict::Distribution,
            marginal: false,
        },
        false => Judgement {
            verdict: Verdict::Refused(failed.join("; ")),
            marginal,
        },
    }
}

/// The largest absolute difference of `candidate` from `reference` relative to the largest
/// magnitude of `reference`, as `ops::comparison` measures a pair: `NaN` when either holds a
/// value that is not finite, or their lengths differ.
pub(super) fn relative_diff(reference: &[f32], candidate: &[f32]) -> f64 {
    if reference.len() != candidate.len() {
        return f64::NAN;
    }
    let (mut most, mut scale) = (0.0_f64, 0.0_f64);
    for (&kept, &next) in reference.iter().zip(candidate) {
        if !kept.is_finite() || !next.is_finite() {
            return f64::NAN;
        }
        most = most.max((f64::from(next) - f64::from(kept)).abs());
        scale = scale.max(f64::from(kept).abs());
    }
    if scale > 0.0 { most / scale } else { most }
}

/// The larger of two differences, `NaN` when either is.
pub(super) fn combine(one: f64, other: f64) -> f64 {
    if one.is_nan() || other.is_nan() {
        f64::NAN
    } else {
        one.max(other)
    }
}

/// The `k` tokens of the largest finite logits of `logits`, the largest first.
pub(super) fn top_tokens(logits: &[f32], k: usize) -> Vec<u32> {
    let mut best: Vec<(f32, u32)> = Vec::with_capacity(k + 1);
    for (token, &logit) in logits.iter().enumerate() {
        if !logit.is_finite() {
            continue;
        }
        if best.len() < k || best.last().is_some_and(|(least, _)| logit > *least) {
            best.push((logit, token as u32));
            best.sort_by(|one, other| other.0.total_cmp(&one.0));
            best.truncate(k);
        }
    }
    best.into_iter().map(|(_, token)| token).collect()
}

/// The chosen tokens and the most likely tokens of every probe row of the first suite among
/// `suites`: what a `Model::forward` probe compares between the two sides.
pub(super) fn agreement<'a>(
    mut suites: impl Iterator<Item = &'a SuiteOutputs>,
) -> (Vec<u32>, Vec<Vec<u32>>) {
    let Some(suite) = suites.next() else {
        return (Vec::new(), Vec::new());
    };
    let mut chosen = Vec::new();
    let mut candidates = Vec::new();
    for step in &suite.steps {
        chosen.extend_from_slice(&step.chosen);
        let width = step.logits.len() / step.rows.max(1);
        if width > 0 {
            candidates.extend(
                step.logits
                    .chunks_exact(width)
                    .map(|row| top_tokens(row, AGREEMENT_TOP)),
            );
        }
    }
    (chosen, candidates)
}

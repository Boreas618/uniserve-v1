//! Matched-sample self-calibrated `NumericGate` for the colocated sanitizer.
//!
//! ## Gate Contract
//! 1. **Hard gates** (zero tolerance):
//!    - 0 crashes, 0 timeouts, 0 hardware GPU faults;
//!    - 100% finite logits across every scored step and rank;
//!    - 0 tampered bytes across every `PoisonPool` bystander/guard block (`0x7FC0_0000`).
//! 2. **Self-calibrated numeric gate**:
//!    - Measure natural FP / 256-expert MoE Top-8 routing JSD baseline `eps_nat_max` and
//!      `eps_nat_mean` (in nats) on pinned Gen 0 `GoldenRef` by re-running the exact same rows of
//!      real traffic in different batch compositions: every real batch of the session that the
//!      sanitizer's memory holds, with its rows in the canonical order of their content, split
//!      `B/2 + B/2` once for each bit of a row index (the rows with the bit clear against the
//!      rows with it set, so every two rows are replayed apart at least once and every row runs
//!      at two positions within a batch when `B >= 3`; a `T/2 + T/2` real prefill split when
//!      `B == 1`). `eps_nat_max` is the largest and `eps_nat_mean` the mean divergence over every
//!      scored row of every batch and split; [`CalibrationBaseline`] states the sample. The same
//!      rows give the same baseline whatever order their requests arrived in.
//!    - Admit candidate iff:
//!      - `d_max <= alpha * max(eps_nat_max, 1e-4)` AND `d_max <= 0.25`
//!      - `d_mean <= alpha * max(eps_nat_mean, 1e-4)` AND `d_mean <= 0.25`
//!        where `alpha = sanitizer_config.tolerance` (default `2.0`, never relaxed on failure).
//! 3. **Offline diagnostics**:
//!    - Per-operator `compare_operators` is NEVER a gating condition (so cross-operator fusions
//!      such as Qwen3.6 `route_lin` pass naturally). It runs only offline AFTER a rejection to
//!      identify the worst-diverging operator for debugging.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use super::poison::PoisonTampering;
use super::replay::{ReplayPlan, ReplayStep, StepOutputs, SuiteOutputs};

/// Minimum natural noise floor (`1e-4` nats) below which `eps_nat` is clamped before multiplying
/// by `sanitizer_config.tolerance`. Internal invariant (never exposed in TOML).
pub(crate) const EPS_MIN_NATS: f64 = 1e-4;

/// Hard internal catastrophic ceiling on Jensen–Shannon divergence (`0.25` nats; note JSD <= ln 2
/// ≈ 0.693 nats). Internal invariant (never exposed in TOML).
pub(crate) const CATASTROPHIC_JS_CAP: f64 = 0.25;

/// Number of top-probability tokens recorded per row for `Model::forward` agreement probes.
const AGREEMENT_TOP: usize = 5;

/// Number of highest-JSD distinct scored rows retained for post-refusal diagnostics.
const WORST_ROWS_KEEP: usize = 3;

/// Per-row diagnostic entry for the highest-diverging scored logits rows, retained in
/// [`GateTally`] and logged strictly on [`Verdict::Refused`] so refusals distinguish
/// committed-token vs rejected-draft spikes (`t_in_stride` vs `accepted_len`) and single-row
/// outliers vs bulk drift (`js_p50` / `js_p95`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct WorstRow {
    pub(crate) step_label: String,
    pub(crate) slot: u32,
    /// 1-based predicted position (`RowPlace::position`).
    pub(crate) pos: u32,
    /// 0-based token index within a decode/verification stride (`0` for prefill or root decode;
    /// `1..stride` for speculative draft positions).
    pub(crate) t_in_stride: u32,
    /// Tokens committed by this slot in this decode/verification step (`1..=stride` when
    /// speculative `lengths` readback is present; `None` for prefill or non-speculative steps).
    /// A row with `t_in_stride >= accepted_len` is a rejected draft rolled back by `commit`.
    pub(crate) accepted_len: Option<u32>,
    pub(crate) js: f64,
    pub(crate) l_inf: f64,
    pub(crate) flipped: bool,
}

/// Natural FP / MoE-routing JSD noise baseline measured on pinned Gen 0 `GoldenRef` via
/// matched-sample bisections of real batches, with the sample it was measured on.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct CalibrationBaseline {
    /// Largest per-row JSD (nats) over every scored row of the sample.
    pub(crate) eps_nat_max: f64,
    /// Mean per-row JSD (nats) over every scored row of the sample.
    pub(crate) eps_nat_mean: f64,
    /// Scored logits rows compared, summed over every batch, bisection and logit-computing rank.
    pub(crate) rows: usize,
    /// Real batches replayed. Zero in a reference published by a build that did not record it.
    #[serde(default)]
    pub(crate) batches: usize,
    /// Bisections replayed, summed over the batches. Zero in a reference published by a build
    /// that did not record it.
    #[serde(default)]
    pub(crate) bisections: usize,
    /// Real requests (distinct real rows) in the widest real batch the calibration split: the
    /// rows a verdict states its bound was calibrated on
    /// ([`proto::replay::calibration_statement`]). Zero in a reference published by a build that
    /// did not record it.
    #[serde(default)]
    pub(crate) requests: usize,
    /// Rows the widest batch placed its real requests in: `requests` itself, or the design width
    /// when fewer real requests were each placed more than once
    /// ([`super::replay::CalibratedPlan::build`]). Zero in a reference published by a build that
    /// did not record it.
    #[serde(default)]
    pub(crate) placements: usize,
    pub(crate) non_finite_rows: usize,
}

/// Full metrics emitted by `NumericGate` across every scored step and logit-computing rank.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct GateMetrics {
    /// Largest per-row Jensen–Shannon divergence between candidate and Gen 0 `GoldenRef` (nats).
    pub(crate) d_max: f64,
    /// Mean per-row Jensen–Shannon divergence between candidate and Gen 0 `GoldenRef` (nats).
    pub(crate) d_mean: f64,
    /// Self-calibrated natural maximum JSD baseline measured on Gen 0 `GoldenRef` (nats).
    pub(crate) eps_nat_max: f64,
    /// Self-calibrated natural mean JSD baseline measured on Gen 0 `GoldenRef` (nats).
    pub(crate) eps_nat_mean: f64,
    /// Real requests in the widest real batch the bounds' calibration split
    /// ([`CalibrationBaseline::requests`]); zero when no calibration ran, as for a candidate that
    /// matched its reference exactly.
    pub(crate) calibration_requests: usize,
    /// Rows the bounds' calibration placed those requests in
    /// ([`CalibrationBaseline::placements`]); zero when no calibration ran.
    pub(crate) calibration_placements: usize,
    /// Effective upper bound applied to `d_max`: `min(alpha * max(eps_nat_max, 1e-4), 0.25)`.
    pub(crate) max_bound: f64,
    /// Effective upper bound applied to `d_mean`: `min(alpha * max(eps_nat_mean, 1e-4), 0.25)`.
    pub(crate) mean_bound: f64,
    /// Largest relative logit difference (telemetry only, not a fixed threshold gate).
    pub(crate) l_inf: f64,
    /// Mean L1 probability distance (telemetry only).
    pub(crate) l1_mean: f64,
    /// Total scored logits rows compared.
    pub(crate) rows: usize,
    /// Total scored logits rows expected across every logit-computing rank in the replay plan
    /// (`0` when constructed directly without a plan tally).
    #[serde(default)]
    pub(crate) expected_rows: usize,
    /// Scored rows whose greedy argmax differed from `GoldenRef`.
    pub(crate) flips: usize,
    /// Draft token mismatches on speculative deployments.
    pub(crate) draft_mismatches: usize,
    /// Scored rows skipped after speculative verification committed a different length.
    pub(crate) diverged_rows: usize,
    /// Speculative draft rows rejected by BOTH reference and candidate
    /// (`t_in_stride >= max(k_ref, k_cand)`). Checked for finite logits (`NaN`/`Inf`) under the
    /// hard gate, but excluded from JSD / `l_inf` / argmax-flip scoring and `B/2` self-calibration
    /// because neither side reads or commits them.
    #[serde(default)]
    pub(crate) rejected_draft_rows: usize,
    /// Number of rows with any non-finite logit (must be 0).
    pub(crate) non_finite_rows: usize,
    /// Number of bystander `PoisonPool` bytes tampered with (must be 0).
    pub(crate) poison_tampered_bytes: usize,
    /// First bystander poison tampering detail, if any.
    pub(crate) poison_tampering: Option<PoisonTampering>,
    /// Scored step with the largest JSD: `(step_index, label, step_max_jsd)`.
    pub(crate) worst_step: Option<(usize, String, f64)>,
    /// Median (p50) per-row JSD across scored rows (telemetry / refusal diagnostics only).
    #[serde(default)]
    pub(crate) js_p50: f64,
    /// 95th-percentile (p95) per-row JSD across scored rows (telemetry / refusal diagnostics only).
    #[serde(default)]
    pub(crate) js_p95: f64,
    /// Up to [`WORST_ROWS_KEEP`] distinct highest-JSD scored rows (logged strictly on refusal).
    #[serde(default)]
    pub(crate) worst_rows: Vec<WorstRow>,
}

impl GateMetrics {
    /// How the verdict states the rows its bounds were calibrated on
    /// ([`proto::replay::calibration_statement`]), or `None` when no calibration ran.
    pub(crate) fn calibration(&self) -> Option<String> {
        (self.calibration_requests > 0).then(|| {
            proto::replay::calibration_statement(
                self.calibration_requests as u64,
                self.calibration_placements as u64,
            )
        })
    }

    /// Formats the retained worst scored rows for refusal-only diagnostics.
    pub(crate) fn format_worst_rows(&self) -> String {
        if self.worst_rows.is_empty() {
            return String::from("none");
        }
        self.worst_rows
            .iter()
            .map(|row| {
                let accepted = row
                    .accepted_len
                    .map_or_else(|| String::from("none"), |len| len.to_string());
                format!(
                    "(slot={} pos={} t_in_stride={} accepted_len={} js={:.6} l_inf={:.6} flip={} \
                     step={:?})",
                    row.slot,
                    row.pos,
                    row.t_in_stride,
                    accepted,
                    row.js,
                    row.l_inf,
                    row.flipped,
                    row.step_label
                )
            })
            .collect::<Vec<_>>()
            .join(" | ")
    }

    /// Emits rejection-only per-row diagnostics (`worst 3 rows` + `p50`/`p95` JSD) without adding
    /// any logging or formatting overhead on the normal admitted/serving path.
    pub(crate) fn log_refusal_diagnostics(&self, context: &str) {
        tracing::warn!(
            context,
            rows = self.rows,
            diverged_rows = self.diverged_rows,
            rejected_draft_rows = self.rejected_draft_rows,
            d_max = self.d_max,
            d_mean = self.d_mean,
            js_p50 = self.js_p50,
            js_p95 = self.js_p95,
            eps_nat_max = self.eps_nat_max,
            eps_nat_mean = self.eps_nat_mean,
            l_inf = self.l_inf,
            worst_rows = %self.format_worst_rows(),
            "sanitizer refusal per-row diagnostics"
        );
    }
}

/// Per-row comparison between two logit vectors of equal vocabulary width.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct RowComparison {
    pub(crate) js: f64,
    pub(crate) l1: f64,
    pub(crate) flipped: bool,
}

/// Reusable per-thread buffers for [`eval_row`] so evaluating many vocabulary-wide logits rows
/// allocates no heap memory per row and computes only one `exp()` per element per side instead of
/// two.
#[derive(Default)]
struct RowScratch {
    exp_kept: Vec<f64>,
    exp_next: Vec<f64>,
}

/// Evaluates one logits row pair `(reference, candidate)` with reusable `scratch`, returning the
/// row's relative difference (`f64::NAN` on non-finite or mismatched lengths) and distribution
/// comparison (`None` on empty, mismatched lengths, or any non-finite logit).
/// A pair of logits rows a tally compares: the reference's, then the candidate's.
type RowPair<'a> = (&'a [f32], &'a [f32]);

/// Per-row coordinates tracked alongside [`RowPair`] to populate [`WorstRow`] diagnostics and
/// distinguish active verification positions (`t_in_stride < max(k_ref, k_cand)`) from
/// doubly-rejected speculative draft slots.
#[derive(Clone, Copy)]
struct RowMeta {
    slot: u32,
    pos: u32,
    t_in_stride: u32,
    accepted_len: Option<u32>,
    /// True strictly when BOTH reference and candidate rejected this speculative draft slot
    /// (`t_in_stride >= max(k_ref, k_cand)`). Checked for finite logits under the hard gate, but
    /// excluded from JSD / `l_inf` / argmax-flip scoring and `B/2` self-calibration.
    rejected_draft: bool,
}

/// Result of evaluating one `(reference, candidate)` logits row pair in parallel.
enum RowOutcome {
    Scored { rel: f64, comparison: RowComparison },
    RejectedFinite,
    NonFinite,
}

/// Returns `(slot, plan_position_1based, t_in_stride)` for every active logits row emitted by
/// `step` under `bucket`, aligned 1-to-1 with `StepOutputs::places` and `StepOutputs::logits`.
fn step_row_coords(
    step: &ReplayStep,
    bucket: &crate::runner::buckets::Bucket,
) -> Vec<(u32, u32, u32)> {
    let rows = &step.columns.rows;
    let offset = |row: u32| rows.query_offsets[row as usize] as usize;
    let decode = bucket.is_decode();
    let mut coords = Vec::with_capacity(step.active_logits_rows(bucket));
    for call in &rows.calls {
        if decode {
            let start = offset(call.rows.start);
            let end = offset(call.rows.end);
            for token in start..end {
                let pos = rows
                    .positions
                    .get(token)
                    .copied()
                    .and_then(|p| u32::try_from(p).ok())
                    .map_or(0, |p| p.saturating_add(1));
                coords.push((call.slot, pos, (token - start) as u32));
            }
        } else {
            for row in call.rows.clone() {
                let token = offset(row + 1).saturating_sub(1);
                let pos = rows
                    .positions
                    .get(token)
                    .copied()
                    .and_then(|p| u32::try_from(p).ok())
                    .map_or(0, |p| p.saturating_add(1));
                coords.push((call.slot, pos, 0));
            }
        }
    }
    coords
}

/// First planned 0-based position of `slot` in `step`, used to seed `accepted_len` on a slot's
/// first decode step when preceding unscored prefill steps carry no `lengths` readback.
fn first_slot_position(step: &ReplayStep, slot: u32) -> Option<u32> {
    let rows = &step.columns.rows;
    let call = rows.calls.iter().find(|call| call.slot == slot)?;
    let start = *rows.query_offsets.get(call.rows.start as usize)? as usize;
    let pos = *rows.positions.get(start)?;
    u32::try_from(pos).ok()
}

/// Computes each slot's committed token delta (`accepted_len`) for a decode/verification step from
/// `prev_lengths` and `next.lengths`.
fn step_slot_accepted_lengths(
    step: &ReplayStep,
    bucket: &crate::runner::buckets::Bucket,
    next: &StepOutputs,
    prev_lengths: &BTreeMap<u32, u32>,
) -> BTreeMap<u32, u32> {
    let mut accepted = BTreeMap::new();
    if !bucket.is_decode() || next.lengths.is_empty() {
        return accepted;
    }
    for (&slot_i32, &cur_len) in step.columns.slots.iter().zip(&next.lengths) {
        let Ok(slot) = u32::try_from(slot_i32) else {
            continue;
        };
        let prev = prev_lengths
            .get(&slot)
            .copied()
            .or_else(|| first_slot_position(step, slot));
        if let Some(delta) = prev.and_then(|prev| cur_len.checked_sub(prev))
            && delta > 0
        {
            accepted.insert(slot, delta);
        }
    }
    accepted
}

/// Updates `prev_lengths` with the committed per-slot lengths reported after `step`.
fn record_slot_lengths(
    step: &ReplayStep,
    outputs: &StepOutputs,
    prev_lengths: &mut BTreeMap<u32, u32>,
) {
    for (&slot_i32, &len) in step.columns.slots.iter().zip(&outputs.lengths) {
        if let Ok(slot) = u32::try_from(slot_i32) {
            prev_lengths.insert(slot, len);
        }
    }
}

/// One reference logits row indexed by `(slot, position)` in [`placed_rows`].
struct PlacedRow<'a> {
    context: u64,
    logits: &'a [f32],
    /// Committed token count (`1..=stride`) of the reference's speculative verification step for
    /// this row's slot, when known from advancing `StepOutputs::lengths`.
    accepted_len: Option<u32>,
    /// Whether the reference actively verified/committed this position (`false` strictly for
    /// rejected speculative draft slots `t_in_stride >= accepted_len`).
    active: bool,
}

/// A reference's logits rows by slot and absolute position: for each, every context the
/// reference computed it in, with the row and its speculative activity ([`placed_rows`]).
type PlacedRows<'a> = BTreeMap<(u32, u32), Vec<PlacedRow<'a>>>;

/// Combines reference and candidate accepted lengths for a speculative step, taking the larger so
/// any position committed by EITHER side is actively scored.
fn combined_accepted_len(k_ref: Option<u32>, k_cand: Option<u32>) -> Option<u32> {
    match (k_ref, k_cand) {
        (Some(r), Some(c)) => Some(r.max(c)),
        (Some(r), None) => Some(r),
        (None, Some(c)) => Some(c),
        (None, None) => None,
    }
}

/// Computes per-row `(accepted_len, active)` for `step.places` from `step.lengths` and
/// `prev_lengths`, updating `prev_lengths` in place.
///
/// Each distinct slot in `step.places` occupies a contiguous slice of `group_len` rows
/// (`group_len == 1` for prefill or non-speculative decode; `group_len == stride > 1` for
/// speculative verification) in exact `step.columns.slots` order matching `step.lengths`. When
/// `step.lengths` is empty or does not match the slot runs, every row is treated as active.
fn ref_step_row_activity(
    step: &StepOutputs,
    prev_lengths: &mut BTreeMap<u32, u32>,
) -> Vec<(Option<u32>, bool)> {
    let mut activity = vec![(None, true); step.places.len()];
    if step.places.is_empty() || step.lengths.is_empty() {
        return activity;
    }

    let mut groups: Vec<(u32, usize, usize, u32)> = Vec::new();
    for (idx, place) in step.places.iter().enumerate() {
        match groups.last_mut() {
            Some(last) if last.0 == place.slot => last.2 += 1,
            _ => groups.push((place.slot, idx, 1, place.position)),
        }
    }
    if groups.len() != step.lengths.len() {
        return activity;
    }

    for (&(slot, start, len, first_pos), &cur_len) in groups.iter().zip(&step.lengths) {
        let prev = prev_lengths
            .get(&slot)
            .copied()
            .or_else(|| first_pos.checked_sub(1));
        if len > 1
            && let Some(delta) = prev.and_then(|p| cur_len.checked_sub(p))
            && delta > 0
        {
            for offset in 0..len {
                let active = (offset as u32) < delta;
                activity[start + offset] = (Some(delta), active);
            }
        }
        prev_lengths.insert(slot, cur_len);
    }
    activity
}

/// One scored step of a gate tally, in `(rank, step)` order: malformed, or its compared rows, a
/// range of the tally's row comparisons.
struct StepWork {
    index: usize,
    label: String,
    kind: StepKind,
}

enum StepKind {
    Malformed,
    Rows { start: usize, len: usize },
}

/// Pairs `reference`'s scored steps with `plan`'s in order, for a reference that states no
/// places of its rows ([`StepOutputs::places`]), as a build before them published, or no
/// speculative decoding, whose places are dropped as it is read: the `n`-th scored step of the
/// one with the `n`-th of the other, row by row. A slot whose committed length differs between the two
/// after a step diverged, and its later rows are not compared. This holds only when both
/// replayed the same steps: a reference whose scored steps differ in number or rows (another
/// speculative stride) is refused as such.
fn by_step_order<'a>(
    (plan, plan_scored): (&ReplayPlan, &[(usize, &ReplayStep)]),
    (ref_scored, candidate): (&[&'a StepOutputs], &'a SuiteOutputs),
    tally: &mut GateTally,
    (step_works, row_tasks, row_meta): (
        &mut Vec<StepWork>,
        &mut Vec<RowPair<'a>>,
        &mut Vec<RowMeta>,
    ),
) {
    let other_steps = "the predecessor's reference states no speculative decoding and replayed \
                       other steps than the target (another speculative configuration): update \
                       the predecessor to a build that states it first";
    if ref_scored.len() != plan_scored.len() {
        step_works.push(StepWork {
            index: 0,
            label: other_steps.into(),
            kind: StepKind::Malformed,
        });
        return;
    }
    let mut diverged = BTreeSet::new();
    let mut prev_ref_lengths = BTreeMap::new();
    let mut prev_cand_lengths = BTreeMap::new();
    let mut scored_cursor = 0_usize;
    for (index, step) in plan.steps.iter().enumerate() {
        let next = &candidate.steps[index];
        if !step.scored {
            record_slot_lengths(step, next, &mut prev_cand_lengths);
            continue;
        }
        let kept = ref_scored[scored_cursor];
        scored_cursor += 1;
        let bucket = &plan.buckets[step.bucket];
        let expected_rows = step.active_logits_rows(bucket);
        tally.expected_rows += expected_rows;
        if kept.rows != expected_rows {
            step_works.push(StepWork {
                index,
                label: other_steps.into(),
                kind: StepKind::Malformed,
            });
            record_slot_lengths(step, kept, &mut prev_ref_lengths);
            record_slot_lengths(step, next, &mut prev_cand_lengths);
            continue;
        }
        let valid_shape = expected_rows > 0
            && next.rows == expected_rows
            && next.logits.len() == kept.logits.len()
            && !kept.logits.is_empty()
            && kept.logits.len().is_multiple_of(expected_rows);
        if !valid_shape {
            step_works.push(StepWork {
                index,
                label: step.label.clone(),
                kind: StepKind::Malformed,
            });
            record_slot_lengths(step, kept, &mut prev_ref_lengths);
            record_slot_lengths(step, next, &mut prev_cand_lengths);
            continue;
        }
        let width = kept.logits.len() / expected_rows;

        let slots = step.logits_slots(bucket);
        let coords = step_row_coords(step, bucket);
        let ref_accepted = step_slot_accepted_lengths(step, bucket, kept, &prev_ref_lengths);
        let cand_accepted = step_slot_accepted_lengths(step, bucket, next, &prev_cand_lengths);
        let compared = |row: usize| slots.get(row).is_none_or(|slot| !diverged.contains(slot));
        let rows: Vec<usize> = (0..kept.rows).filter(|&row| compared(row)).collect();
        tally.diverged_rows += kept.rows - rows.len();

        let start = row_tasks.len();
        for &row_idx in &rows {
            let lo = row_idx * width;
            let hi = (row_idx + 1) * width;
            row_tasks.push((&kept.logits[lo..hi], &next.logits[lo..hi]));
            let (slot, pos, t_in_stride) = coords
                .get(row_idx)
                .copied()
                .unwrap_or_else(|| (slots.get(row_idx).copied().unwrap_or(0), 0, 0));
            let k_ref = ref_accepted.get(&slot).copied();
            let k_cand = cand_accepted.get(&slot).copied();
            let ref_active = k_ref.is_none_or(|k| t_in_stride < k);
            let cand_active = k_cand.is_none_or(|k| t_in_stride < k);
            row_meta.push(RowMeta {
                slot,
                pos,
                t_in_stride,
                accepted_len: combined_accepted_len(k_ref, k_cand),
                rejected_draft: !ref_active && !cand_active,
            });
        }
        step_works.push(StepWork {
            index,
            label: step.label.clone(),
            kind: StepKind::Rows {
                start,
                len: rows.len(),
            },
        });

        // Count draft mismatches on speculative deployments when active compared rows agree.
        let step_slots = &step.columns.slots[..];
        let alike = rows
            .iter()
            .zip(&row_meta[start..start + rows.len()])
            .filter(|(_, meta)| !meta.rejected_draft)
            .all(|(&row, _)| kept.chosen.get(row) == next.chosen.get(row));
        if alike {
            tally.draft_mismatches += step_slots
                .iter()
                .zip(kept.futures.iter().zip(&next.futures))
                .filter(|(slot, _)| !diverged.contains(&(**slot as u32)))
                .map(|(_, (kept, next))| {
                    kept.iter()
                        .zip(next)
                        .skip(1)
                        .filter(|(a, b)| a != b)
                        .count()
                })
                .sum::<usize>();
        }
        for (slot, (kept_len, next_len)) in step_slots
            .iter()
            .zip(kept.lengths.iter().zip(&next.lengths))
        {
            if kept_len != next_len {
                diverged.insert(*slot as u32);
            }
        }
        record_slot_lengths(step, kept, &mut prev_ref_lengths);
        record_slot_lengths(step, next, &mut prev_cand_lengths);
    }
}

/// The logits rows of `steps` (all steps of a reference suite, tracking speculative lengths across
/// unscored and scored steps while indexing scored rows) by what each predicts
/// ([`RowPlace`](super::replay::RowPlace)): for each slot and absolute position, every context the
/// reference computed it in, with its logits row and speculative activity.
/// `None` when a scored step states no place for some of its rows, or logits that its rows do not
/// divide.
fn placed_rows<'a>(steps: &'a [StepOutputs]) -> Option<PlacedRows<'a>> {
    let mut rows = PlacedRows::new();
    let mut prev_lengths = BTreeMap::new();
    for step in steps {
        let activity = ref_step_row_activity(step, &mut prev_lengths);
        if !step.scored {
            continue;
        }
        if step.rows == 0
            || step.places.len() != step.rows
            || step.logits.is_empty()
            || !step.logits.len().is_multiple_of(step.rows)
        {
            return None;
        }
        let width = step.logits.len() / step.rows;
        for ((place, logits), (accepted_len, active)) in step
            .places
            .iter()
            .zip(step.logits.chunks_exact(width))
            .zip(activity)
        {
            rows.entry((place.slot, place.position))
                .or_default()
                .push(PlacedRow {
                    context: place.context,
                    logits,
                    accepted_len,
                    active,
                });
        }
    }
    Some(rows)
}

/// Checks that both rows in a doubly-rejected speculative draft pair have identical non-empty
/// vocabulary width and 100% finite logits (hard-gate check without softmax/JSD work).
fn check_finite_pair(reference: &[f32], candidate: &[f32]) -> bool {
    !reference.is_empty()
        && reference.len() == candidate.len()
        && reference
            .iter()
            .zip(candidate)
            .all(|(&k, &n)| k.is_finite() && n.is_finite())
}

fn eval_row(
    reference: &[f32],
    candidate: &[f32],
    scratch: &mut RowScratch,
) -> (f64, Option<RowComparison>) {
    if reference.is_empty() || reference.len() != candidate.len() {
        return (f64::NAN, None);
    }

    // Pass 1: verify finiteness, find per-side maxima/argmax, compute relative-difference
    // aggregates, and detect exact equality in a single scan.
    let mut largest_k = f64::NEG_INFINITY;
    let mut largest_n = f64::NEG_INFINITY;
    let mut chose = 0_usize;
    let mut chooses = 0_usize;
    let mut most = 0.0_f64;
    let mut scale = 0.0_f64;
    let mut all_equal = true;

    for (index, (&k_raw, &n_raw)) in reference.iter().zip(candidate).enumerate() {
        if !k_raw.is_finite() || !n_raw.is_finite() {
            return (f64::NAN, None);
        }
        let k = f64::from(k_raw);
        let n = f64::from(n_raw);
        if k > largest_k {
            largest_k = k;
            chose = index;
        }
        if n > largest_n {
            largest_n = n;
            chooses = index;
        }
        if k_raw != n_raw {
            all_equal = false;
            most = most.max((n - k).abs());
        }
        scale = scale.max(k.abs());
    }

    let rel = if scale > 0.0 { most / scale } else { most };

    // Identical finite rows have identical softmax distributions, zero divergence, and zero flips.
    if all_equal {
        return (
            0.0,
            Some(RowComparison {
                js: 0.0,
                l1: 0.0,
                flipped: false,
            }),
        );
    }

    // Pass 2: compute unnormalized probabilities once per element into reusable scratch buffers.
    let len = reference.len();
    scratch.exp_kept.clear();
    scratch
        .exp_kept
        .reserve(len.saturating_sub(scratch.exp_kept.capacity()));
    scratch.exp_next.clear();
    scratch
        .exp_next
        .reserve(len.saturating_sub(scratch.exp_next.capacity()));

    let mut sum_k = 0.0_f64;
    let mut sum_n = 0.0_f64;
    for (&k_raw, &n_raw) in reference.iter().zip(candidate) {
        let ek = (f64::from(k_raw) - largest_k).exp();
        let en = (f64::from(n_raw) - largest_n).exp();
        sum_k += ek;
        sum_n += en;
        scratch.exp_kept.push(ek);
        scratch.exp_next.push(en);
    }
    if !sum_k.is_finite() || sum_k <= 0.0 || !sum_n.is_finite() || sum_n <= 0.0 {
        return (f64::NAN, None);
    }

    let offset_k = largest_k + sum_k.ln();
    let offset_n = largest_n + sum_n.ln();
    let inv_sum_k = 1.0 / sum_k;
    let inv_sum_n = 1.0 / sum_n;

    // Pass 3: accumulate Jensen–Shannon divergence and L1 distance without recomputing `exp()`.
    let mut js = 0.0_f64;
    let mut l1 = 0.0_f64;
    for (((&k_raw, &n_raw), &ek), &en) in reference
        .iter()
        .zip(candidate)
        .zip(&scratch.exp_kept)
        .zip(&scratch.exp_next)
    {
        let p = ek * inv_sum_k;
        let q = en * inv_sum_n;
        let m = 0.5 * (p + q);
        if m > 0.0 {
            let lm = m.ln();
            if p > 0.0 {
                let a = f64::from(k_raw) - offset_k;
                js += 0.5 * p * (a - lm);
            }
            if q > 0.0 {
                let b = f64::from(n_raw) - offset_n;
                js += 0.5 * q * (b - lm);
            }
        }
        l1 += (p - q).abs();
    }

    (
        rel,
        Some(RowComparison {
            js: js.max(0.0),
            l1,
            flipped: chose != chooses,
        }),
    )
}

/// Computes the Jensen–Shannon divergence (in nats), L1 distance, and argmax flip flag between
/// `reference` and `candidate` logit rows.
///
/// Returns `None` if lengths differ, either row is empty, or ANY logit on either side is non-finite
/// (`NaN`, `+inf`, `-inf`).
#[cfg(test)]
pub(crate) fn row_jsd(reference: &[f32], candidate: &[f32]) -> Option<RowComparison> {
    let mut scratch = RowScratch::default();
    eval_row(reference, candidate, &mut scratch).1
}

/// Per-host tally of scored logits comparisons merged across hosts in rank order via
/// `Peers::agree`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct GateTally {
    pub(crate) l_inf: f64,
    pub(crate) worst_step: Option<(usize, String, f64)>,
    pub(crate) js: Vec<f64>,
    pub(crate) l1: Vec<f64>,
    pub(crate) flips: usize,
    pub(crate) draft_mismatches: usize,
    pub(crate) diverged_rows: usize,
    /// Speculative draft rows rejected by both reference and candidate (finiteness-checked only).
    #[serde(default)]
    pub(crate) rejected_draft_rows: usize,
    pub(crate) expected_rows: usize,
    pub(crate) non_finite_rows: usize,
    pub(crate) suite_mismatch: bool,
    pub(crate) poison_tampered_bytes: usize,
    pub(crate) poison_tampering: Option<PoisonTampering>,
    /// Up to [`WORST_ROWS_KEEP`] distinct highest-JSD scored rows for refusal-only diagnostics.
    #[serde(default)]
    pub(crate) worst_rows: Vec<WorstRow>,
}

impl GateTally {
    /// Tallies every scored step of `candidate` against `reference` across local ranks.
    pub(crate) fn of(
        plan: &ReplayPlan,
        references: &[Option<&SuiteOutputs>],
        candidates: &[Option<SuiteOutputs>],
    ) -> Self {
        let candidate_refs: Vec<Option<&SuiteOutputs>> =
            candidates.iter().map(Option::as_ref).collect();
        Self::of_refs(plan, references, &candidate_refs)
    }

    /// Borrowed counterpart of [`Self::of`] evaluating every scored logits row in parallel across
    /// bounded host threads while preserving exact `(rank, step, row)` reduction order.
    pub(crate) fn of_refs(
        plan: &ReplayPlan,
        references: &[Option<&SuiteOutputs>],
        candidates: &[Option<&SuiteOutputs>],
    ) -> Self {
        let mut tally = Self::default();
        let mut step_works: Vec<StepWork> = Vec::new();
        let mut row_tasks: Vec<RowPair<'_>> = Vec::new();
        let mut row_meta: Vec<RowMeta> = Vec::new();
        let plan_scored: Vec<(usize, &ReplayStep)> = plan
            .steps
            .iter()
            .enumerate()
            .filter(|(_, step)| step.scored)
            .collect();

        if references.len() != candidates.len() {
            step_works.push(StepWork {
                index: 0,
                label: "rank count mismatch".into(),
                kind: StepKind::Malformed,
            });
        }
        for (reference, candidate) in references.iter().zip(candidates) {
            let (reference, candidate) = match (reference, candidate) {
                (Some(reference), Some(candidate)) => (reference, candidate),
                (None, None) => continue,
                (Some(_), None) | (None, Some(_)) => {
                    step_works.push(StepWork {
                        index: 0,
                        label: "missing rank outputs".into(),
                        kind: StepKind::Malformed,
                    });
                    continue;
                }
            };
            // `candidate` was executed against `plan`, so its steps must match `plan` 1-to-1.
            // `reference` may come from a predecessor epoch whose replay ran other steps: another
            // `chunked_prefill_size` splits the prefill into other chunks, and another
            // speculative stride verifies other numbers of positions per decode step and so takes
            // other numbers of steps. Its rows are therefore paired with the candidate's by what
            // each row's logits predict (`replay::RowPlace`): the slot, the absolute position, and the
            // context the row is conditioned on, never by step order.
            let candidate_matches_plan = candidate.steps.len() == plan.steps.len()
                && candidate
                    .steps
                    .iter()
                    .zip(&plan.steps)
                    .all(|(out, step)| out.scored == step.scored);
            if !candidate_matches_plan {
                step_works.push(StepWork {
                    index: 0,
                    label: "suite length mismatch".into(),
                    kind: StepKind::Malformed,
                });
                continue;
            }
            let ref_scored = reference.scored_steps();
            if ref_scored.iter().all(|step| step.places.is_empty()) {
                // A reference published before rows stated their places is aligned by step
                // order, which holds only for replays of the same steps.
                by_step_order(
                    (plan, &plan_scored),
                    (&ref_scored, candidate),
                    &mut tally,
                    (&mut step_works, &mut row_tasks, &mut row_meta),
                );
                continue;
            }
            let Some(kept_rows) = placed_rows(&reference.steps) else {
                step_works.push(StepWork {
                    index: 0,
                    label: "reference rows whose places or logits its rows do not match".into(),
                    kind: StepKind::Malformed,
                });
                continue;
            };

            let mut prev_lengths = BTreeMap::new();
            let mut ordinal = 0_usize;
            for (index, step) in plan.steps.iter().enumerate() {
                let next = &candidate.steps[index];
                if !step.scored {
                    record_slot_lengths(step, next, &mut prev_lengths);
                    continue;
                }
                let step_ordinal = ordinal;
                ordinal += 1;
                let bucket = &plan.buckets[step.bucket];
                let active = step.active_logits_rows(bucket);
                let valid_shape = active > 0
                    && next.rows == active
                    && next.places.len() == active
                    && !next.logits.is_empty()
                    && next.logits.len().is_multiple_of(active);
                if !valid_shape {
                    tally.expected_rows += active;
                    step_works.push(StepWork {
                        index,
                        label: step.label.clone(),
                        kind: StepKind::Malformed,
                    });
                    record_slot_lengths(step, next, &mut prev_lengths);
                    continue;
                }
                let width = next.logits.len() / active;
                let coords = step_row_coords(step, bucket);
                let accepted = step_slot_accepted_lengths(step, bucket, next, &prev_lengths);

                // A row the reference computed at the same slot and position is expected; it is
                // compared when the reference computed it in the same context, and diverged
                // otherwise (an earlier token of the slot differs). A row at a position the
                // reference never computed is no row of the comparison.
                let start = row_tasks.len();
                let mut compared = 0;
                for (row, place) in next.places.iter().enumerate() {
                    let Some(kept) = kept_rows.get(&(place.slot, place.position)) else {
                        continue;
                    };
                    tally.expected_rows += 1;
                    let t_in_stride = coords.get(row).map_or(0, |&(_, _, t)| t);
                    let cand_accepted = accepted.get(&place.slot).copied();
                    let cand_active = cand_accepted.is_none_or(|k| t_in_stride < k);
                    match kept.iter().find(|row_ref| row_ref.context == place.context) {
                        Some(row_ref) if row_ref.logits.len() == width => {
                            let lo = row * width;
                            row_tasks.push((row_ref.logits, &next.logits[lo..lo + width]));
                            row_meta.push(RowMeta {
                                slot: place.slot,
                                pos: place.position,
                                t_in_stride,
                                accepted_len: combined_accepted_len(
                                    row_ref.accepted_len,
                                    cand_accepted,
                                ),
                                rejected_draft: !row_ref.active && !cand_active,
                            });
                            compared += 1;
                        }
                        Some(_) => {
                            // The same prediction with logits of another width: malformed.
                            row_tasks.push((&[], &next.logits[row * width..(row + 1) * width]));
                            row_meta.push(RowMeta {
                                slot: place.slot,
                                pos: place.position,
                                t_in_stride,
                                accepted_len: cand_accepted,
                                rejected_draft: false,
                            });
                            compared += 1;
                        }
                        None => tally.diverged_rows += 1,
                    }
                }
                step_works.push(StepWork {
                    index,
                    label: step.label.clone(),
                    kind: StepKind::Rows {
                        start,
                        len: compared,
                    },
                });

                // Draft mismatches, where the reference ran this very step (the same predictions
                // in the same order) and its chosen tokens agree: a speculative deployment's
                // proposals for the slots' next steps.
                if let Some(kept) = ref_scored.get(step_ordinal)
                    && kept.places == next.places
                    && kept.chosen == next.chosen
                {
                    tally.draft_mismatches += kept
                        .futures
                        .iter()
                        .zip(&next.futures)
                        .map(|(kept, next)| {
                            kept.iter()
                                .zip(next)
                                .skip(1)
                                .filter(|(a, b)| a != b)
                                .count()
                        })
                        .sum::<usize>();
                }
                record_slot_lengths(step, next, &mut prev_lengths);
            }
        }

        // Evaluate all compared logits rows in parallel across bounded host threads: active
        // positions run full JSD / L1 / argmax evaluation, while doubly-rejected speculative draft
        // slots run the hard-gate finiteness and width check without polluting JSD or B/2 noise.
        let total_rows = row_tasks.len();
        let eval_task = |(kept, next): RowPair<'_>, meta: RowMeta, scratch: &mut RowScratch| {
            if meta.rejected_draft {
                if check_finite_pair(kept, next) {
                    RowOutcome::RejectedFinite
                } else {
                    RowOutcome::NonFinite
                }
            } else {
                match eval_row(kept, next, scratch) {
                    (rel, Some(comparison)) => RowOutcome::Scored { rel, comparison },
                    (_, None) => RowOutcome::NonFinite,
                }
            }
        };
        let row_results: Vec<RowOutcome> = if total_rows == 0 {
            Vec::new()
        } else {
            let threads = std::thread::available_parallelism()
                .map_or(1, std::num::NonZeroUsize::get)
                .min(total_rows);
            if threads <= 1 {
                let mut scratch = RowScratch::default();
                row_tasks
                    .iter()
                    .zip(&row_meta)
                    .map(|(&pair, &meta)| eval_task(pair, meta, &mut scratch))
                    .collect()
            } else {
                let chunk_size = total_rows.div_ceil(threads);
                let chunks: Vec<Vec<RowOutcome>> = std::thread::scope(|scope| {
                    let handles: Vec<_> = row_tasks
                        .chunks(chunk_size)
                        .zip(row_meta.chunks(chunk_size))
                        .map(|(task_chunk, meta_chunk)| {
                            scope.spawn(move || {
                                let mut scratch = RowScratch::default();
                                task_chunk
                                    .iter()
                                    .zip(meta_chunk)
                                    .map(|(&pair, &meta)| eval_task(pair, meta, &mut scratch))
                                    .collect::<Vec<_>>()
                            })
                        })
                        .collect();
                    handles
                        .into_iter()
                        .map(|handle| match handle.join() {
                            Ok(rows) => rows,
                            Err(payload) => std::panic::resume_unwind(payload),
                        })
                        .collect()
                });
                let mut flat = Vec::with_capacity(total_rows);
                for part in chunks {
                    flat.extend(part);
                }
                flat
            }
        };

        // Reduce per-row results in exact `(rank, step, row)` order so `l_inf`, `worst_step`,
        // and the metric vectors match sequential evaluation identically.
        tally.js.reserve(total_rows);
        tally.l1.reserve(total_rows);
        for step in step_works {
            match step.kind {
                StepKind::Malformed => {
                    tally.suite_mismatch = true;
                    tally.l_inf = f64::NAN;
                    tally.note_step((step.index, step.label, f64::NAN));
                }
                StepKind::Rows { start, len } => {
                    let mut step_max_js = 0.0_f64;
                    let mut step_non_finite = false;
                    for (&meta, outcome) in row_meta[start..start + len]
                        .iter()
                        .zip(&row_results[start..start + len])
                    {
                        match *outcome {
                            RowOutcome::Scored {
                                rel,
                                comparison: row,
                            } => {
                                tally.l_inf = combine(tally.l_inf, rel);
                                tally.js.push(row.js);
                                tally.l1.push(row.l1);
                                tally.flips += usize::from(row.flipped);
                                step_max_js = step_max_js.max(row.js);
                                if tally.qualifies_worst_row(row.js) {
                                    tally.note_worst_row(WorstRow {
                                        step_label: step.label.clone(),
                                        slot: meta.slot,
                                        pos: meta.pos,
                                        t_in_stride: meta.t_in_stride,
                                        accepted_len: meta.accepted_len,
                                        js: row.js,
                                        l_inf: rel,
                                        flipped: row.flipped,
                                    });
                                }
                            }
                            RowOutcome::RejectedFinite => {
                                tally.rejected_draft_rows += 1;
                            }
                            RowOutcome::NonFinite => {
                                tally.non_finite_rows += 1;
                                tally.l_inf = f64::NAN;
                                step_non_finite = true;
                                tally.note_worst_row(WorstRow {
                                    step_label: step.label.clone(),
                                    slot: meta.slot,
                                    pos: meta.pos,
                                    t_in_stride: meta.t_in_stride,
                                    accepted_len: meta.accepted_len,
                                    js: f64::NAN,
                                    l_inf: f64::NAN,
                                    flipped: false,
                                });
                            }
                        }
                    }
                    let step_score = if step_non_finite {
                        f64::NAN
                    } else {
                        step_max_js
                    };
                    tally.note_step((step.index, step.label, step_score));
                }
            }
        }

        tally
    }

    /// Tallies the ranks of a host that holds no reference to compare their logits with.
    ///
    /// Nothing of these ranks is scored: they add no compared and no expected row, so the
    /// verdict's divergences are those of the hosts that hold the reference. The hard gates still
    /// apply to them: every rank that computes logits must have produced outputs shaped as
    /// `plan` states (a suite mismatch otherwise), and every scored logits row must be finite.
    /// `candidates` states, for each local rank, whether it computes logits and what it produced.
    pub(crate) fn unreferenced(
        plan: &ReplayPlan,
        candidates: &[(bool, Option<&SuiteOutputs>)],
    ) -> Self {
        let mut tally = Self::default();
        let malformed = |tally: &mut Self, index: usize, label: &str| {
            tally.suite_mismatch = true;
            tally.l_inf = f64::NAN;
            tally.note_step((index, label.to_owned(), f64::NAN));
        };

        for &(computes_logits, candidate) in candidates {
            let candidate = match (computes_logits, candidate) {
                (true, Some(candidate)) => candidate,
                (false, None) => continue,
                (true, None) | (false, Some(_)) => {
                    malformed(&mut tally, 0, "missing rank outputs");
                    continue;
                }
            };
            let matches_plan = candidate.steps.len() == plan.steps.len()
                && candidate
                    .steps
                    .iter()
                    .zip(&plan.steps)
                    .all(|(out, step)| out.scored == step.scored);
            if !matches_plan {
                malformed(&mut tally, 0, "suite length mismatch");
                continue;
            }

            for (index, (step, out)) in plan.steps.iter().zip(&candidate.steps).enumerate() {
                if !step.scored {
                    continue;
                }
                let expected_rows = step.active_logits_rows(&plan.buckets[step.bucket]);
                let valid_shape = expected_rows > 0
                    && out.rows == expected_rows
                    && !out.logits.is_empty()
                    && out.logits.len().is_multiple_of(expected_rows);
                if !valid_shape {
                    malformed(&mut tally, index, &step.label);
                    continue;
                }

                let width = out.logits.len() / expected_rows;
                let non_finite = out
                    .logits
                    .chunks_exact(width)
                    .filter(|row| row.iter().any(|logit| !logit.is_finite()))
                    .count();
                if non_finite > 0 {
                    tally.non_finite_rows += non_finite;
                    tally.l_inf = f64::NAN;
                    tally.note_step((index, step.label.clone(), f64::NAN));
                }
            }
        }
        tally
    }

    /// Records bystander poison tampering findings from this host's ranks.
    pub(crate) fn record_poison(&mut self, tampering: Option<PoisonTampering>) {
        if let Some(found) = tampering {
            self.poison_tampered_bytes += found.tampered_bytes;
            if self.poison_tampering.is_none() {
                self.poison_tampering = Some(found);
            }
        }
    }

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

    fn qualifies_worst_row(&self, js: f64) -> bool {
        js.is_nan()
            || self.worst_rows.len() < WORST_ROWS_KEEP
            || self
                .worst_rows
                .last()
                .is_none_or(|tail| !tail.js.is_nan() && js > tail.js)
    }

    fn note_worst_row(&mut self, candidate: WorstRow) {
        if let Some(existing) = self.worst_rows.iter_mut().find(|held| {
            held.slot == candidate.slot
                && held.pos == candidate.pos
                && held.t_in_stride == candidate.t_in_stride
                && held.step_label == candidate.step_label
        }) {
            if worst_row_order(&candidate, existing).is_lt() {
                *existing = candidate;
                self.worst_rows.sort_by(worst_row_order);
            }
            return;
        }
        self.worst_rows.push(candidate);
        self.worst_rows.sort_by(worst_row_order);
        self.worst_rows.truncate(WORST_ROWS_KEEP);
    }

    /// Merges another host's tally in rank order.
    pub(crate) fn merge(&mut self, later: Self) {
        self.l_inf = combine(self.l_inf, later.l_inf);
        if let Some(step) = later.worst_step {
            self.note_step(step);
        }
        for row in later.worst_rows {
            self.note_worst_row(row);
        }
        self.js.extend(later.js);
        self.l1.extend(later.l1);
        self.flips += later.flips;
        self.draft_mismatches += later.draft_mismatches;
        self.diverged_rows += later.diverged_rows;
        self.rejected_draft_rows += later.rejected_draft_rows;
        self.expected_rows += later.expected_rows;
        self.non_finite_rows += later.non_finite_rows;
        self.suite_mismatch |= later.suite_mismatch;
        self.poison_tampered_bytes += later.poison_tampered_bytes;
        if self.poison_tampering.is_none() {
            self.poison_tampering = later.poison_tampering;
        }
    }

    /// Returns `true` iff every hard gate passed (`non_finite_rows == 0`, `!suite_mismatch`,
    /// `poison_tampered_bytes == 0`, `!js.is_empty()`), layout was not reordered, AND every scored
    /// row matched with exact zero divergence (`d_max == 0.0`, `d_mean == 0.0`, `flips == 0`).
    ///
    /// Delegates to the Verus-verified predicate [`hlse_core::sanitizer::may_skip_calibration`]
    /// so `LazySkipOnNonZeroDiff` is enforced by `hlse-core`.
    pub(crate) fn is_exact_zero_match(&self, reordered: bool) -> bool {
        let all_zero = self.js.iter().all(|&js| js == 0.0);
        let incomplete_coverage = self.expected_rows > 0
            && self.js.len() + self.diverged_rows + self.rejected_draft_rows < self.expected_rows;
        let summary = hlse_core::sanitizer::ReplayTallySummary {
            rows: self.js.len() as u64,
            d_max_zero: all_zero,
            d_mean_zero: all_zero,
            flips: self.flips as u64,
            poison_tampered_bytes: self.poison_tampered_bytes as u64,
            non_finite_rows: self.non_finite_rows as u64,
            suite_mismatch: self.suite_mismatch || incomplete_coverage,
            reordered,
        };
        hlse_core::sanitizer::may_skip_calibration(&summary)
    }

    /// Reduces a `GoldenRef` full-vs-half tally over `batches` real batches, `bisections`
    /// bisections and a widest batch of `requests` real requests into a
    /// [`CalibrationBaseline`]: the maximum and the mean of every scored row's divergence.
    ///
    /// Never records a 0-row or incomplete calibration as `0.0` noise: missing ranks, truncated
    /// rows, or zero compared rows produce `NaN` so both `Session::ensure_calibrated` and
    /// [`evaluate_gate`] fail cleanly.
    pub(crate) fn into_calibration(
        self,
        batches: usize,
        bisections: usize,
        requests: usize,
        placements: usize,
    ) -> CalibrationBaseline {
        let rows = self.js.len();
        let incomplete = rows == 0
            || (self.expected_rows > 0
                && rows + self.diverged_rows + self.rejected_draft_rows < self.expected_rows);
        let invalid = self.non_finite_rows > 0 || self.suite_mismatch || incomplete;
        let (eps_nat_max, eps_nat_mean) = if invalid {
            (f64::NAN, f64::NAN)
        } else {
            (
                self.js.iter().copied().fold(0.0, f64::max),
                self.js.iter().sum::<f64>() / rows as f64,
            )
        };
        CalibrationBaseline {
            eps_nat_max,
            eps_nat_mean,
            rows,
            batches,
            bisections,
            requests,
            placements,
            non_finite_rows: self.non_finite_rows,
        }
    }

    /// Reduces a candidate-vs-`GoldenRef` tally into [`GateMetrics`] under `calibration` and
    /// `tolerance` (`alpha`).
    pub(crate) fn into_metrics(
        mut self,
        calibration: CalibrationBaseline,
        tolerance: f64,
    ) -> GateMetrics {
        let rows = self.js.len();
        let incomplete = rows == 0
            || (self.expected_rows > 0
                && rows + self.diverged_rows + self.rejected_draft_rows < self.expected_rows);
        let (d_max, d_mean, l1_mean, js_p50, js_p95) =
            if self.non_finite_rows > 0 || self.suite_mismatch || incomplete {
                (f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN)
            } else {
                let count = rows as f64;
                let d_max = self.js.iter().copied().fold(0.0, f64::max);
                let d_mean = self.js.iter().sum::<f64>() / count;
                let l1_mean = self.l1.iter().sum::<f64>() / count;
                let (js_p50, js_p95) = if d_max == 0.0 {
                    (0.0, 0.0)
                } else {
                    self.js.sort_unstable_by(f64::total_cmp);
                    (self.js[(rows - 1) / 2], self.js[((rows - 1) * 95) / 100])
                };
                (d_max, d_mean, l1_mean, js_p50, js_p95)
            };
        let max_bound =
            (tolerance * calibration.eps_nat_max.max(EPS_MIN_NATS)).min(CATASTROPHIC_JS_CAP);
        let mean_bound =
            (tolerance * calibration.eps_nat_mean.max(EPS_MIN_NATS)).min(CATASTROPHIC_JS_CAP);

        GateMetrics {
            d_max,
            d_mean,
            eps_nat_max: calibration.eps_nat_max,
            eps_nat_mean: calibration.eps_nat_mean,
            calibration_requests: calibration.requests,
            calibration_placements: calibration.placements,
            max_bound,
            mean_bound,
            l_inf: self.l_inf,
            l1_mean,
            rows,
            expected_rows: self.expected_rows,
            flips: self.flips,
            draft_mismatches: self.draft_mismatches,
            diverged_rows: self.diverged_rows,
            rejected_draft_rows: self.rejected_draft_rows,
            non_finite_rows: self.non_finite_rows,
            poison_tampered_bytes: self.poison_tampered_bytes,
            poison_tampering: self.poison_tampering,
            worst_step: self.worst_step,
            js_p50,
            js_p95,
            worst_rows: self.worst_rows,
        }
    }
}

/// Deterministic descending severity ordering for [`WorstRow`]: `NaN` first, then descending JSD,
/// descending `l_inf`, and ascending `(slot, pos, t_in_stride, step_label)`.
fn worst_row_order(a: &WorstRow, b: &WorstRow) -> std::cmp::Ordering {
    use std::cmp::Ordering;
    match (a.js.is_nan(), b.js.is_nan()) {
        (true, false) => Ordering::Less,
        (false, true) => Ordering::Greater,
        (true, true) => (a.slot, a.pos, a.t_in_stride, &a.step_label).cmp(&(
            b.slot,
            b.pos,
            b.t_in_stride,
            &b.step_label,
        )),
        (false, false) => {
            b.js.total_cmp(&a.js)
                .then_with(|| match (a.l_inf.is_nan(), b.l_inf.is_nan()) {
                    (true, false) => Ordering::Less,
                    (false, true) => Ordering::Greater,
                    (true, true) => Ordering::Equal,
                    (false, false) => b.l_inf.total_cmp(&a.l_inf),
                })
                .then_with(|| {
                    (a.slot, a.pos, a.t_in_stride, &a.step_label).cmp(&(
                        b.slot,
                        b.pos,
                        b.t_in_stride,
                        &b.step_label,
                    ))
                })
        }
    }
}

/// Offline post-rejection per-operator diagnostic summary (never gates admission).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct OperatorCheck {
    pub(crate) step: String,
    pub(crate) changed: Vec<String>,
    pub(crate) calls: usize,
    pub(crate) largest: f64,
    pub(crate) worst: Option<String>,
    pub(crate) refused: Option<String>,
}

/// The sanitizer's admission verdict.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) enum Verdict {
    /// Passed all hard gates (finite logits, 0 bystander poison tampering) and matched-sample
    /// `B/2` self-calibrated `NumericGate`.
    Admitted,
    /// Rejected, naming the exact hard or calibrated numeric gate(s) that failed.
    Refused(String),
}

/// Evaluates [`GateMetrics`] under the hard gates and matched-sample `B/2` self-calibrated
/// `NumericGate`.
///
/// Admission requires ALL of:
/// 1. `tolerance` finite and `> 0.0` (never relaxed on failure);
/// 2. `poison_tampered_bytes == 0` (byte-exact bystander `PoisonPool` integrity);
/// 3. `non_finite_rows == 0`, `rows > 0`, and all `d_max` / `d_mean` / `eps_nat` finite;
/// 4. `d_max <= alpha * max(eps_nat_max, 1e-4)` AND `d_max <= 0.25`;
/// 5. `d_mean <= alpha * max(eps_nat_mean, 1e-4)` AND `d_mean <= 0.25`.
///
/// Per-operator comparison is strictly excluded from this gate and runs only offline after a
/// refusal.
pub(crate) fn evaluate_gate(metrics: &GateMetrics, tolerance: f64) -> Verdict {
    let mut failed = Vec::new();

    if !tolerance.is_finite() || tolerance <= 0.0 {
        failed.push(format!("invalid sanitizer tolerance {tolerance}"));
    }
    if metrics.poison_tampered_bytes > 0 {
        let detail = match &metrics.poison_tampering {
            Some(tampering) => tampering.to_string(),
            None => format!(
                "poison pool bystander tampering: {} bytes modified",
                metrics.poison_tampered_bytes
            ),
        };
        failed.push(detail);
    }
    if metrics.non_finite_rows > 0 || !metrics.d_max.is_finite() || !metrics.d_mean.is_finite() {
        failed.push(format!(
            "non-finite logits or mismatched replay steps ({} non-finite rows)",
            metrics.non_finite_rows
        ));
    }
    if !metrics.eps_nat_max.is_finite() || !metrics.eps_nat_mean.is_finite() {
        failed.push("GoldenRef B/2 self-calibration produced non-finite logits".to_owned());
    }
    if metrics.rows == 0 {
        failed.push("no scored logits rows were produced".to_owned());
    } else if metrics.expected_rows > 0
        && metrics.rows + metrics.diverged_rows + metrics.rejected_draft_rows
            < metrics.expected_rows
    {
        failed.push(format!(
            "incomplete replay coverage: compared {} (+ {} diverged, {} rejected drafts) of {} \
             expected scored rows",
            metrics.rows, metrics.diverged_rows, metrics.rejected_draft_rows, metrics.expected_rows
        ));
    }
    if !failed.is_empty() {
        return Verdict::Refused(failed.join("; "));
    }

    let calibrated_max = tolerance * metrics.eps_nat_max.max(EPS_MIN_NATS);
    let calibrated_mean = tolerance * metrics.eps_nat_mean.max(EPS_MIN_NATS);

    if metrics.d_max > CATASTROPHIC_JS_CAP {
        failed.push(format!(
            "d_max {:.6} nats exceeds catastrophic cap {CATASTROPHIC_JS_CAP}",
            metrics.d_max
        ));
    } else if metrics.d_max > calibrated_max {
        failed.push(format!(
            "d_max {:.6} nats exceeds calibrated bound {:.6} (alpha={} * max(eps_nat_max={:.6}, \
             {EPS_MIN_NATS}))",
            metrics.d_max, calibrated_max, tolerance, metrics.eps_nat_max
        ));
    }

    if metrics.d_mean > CATASTROPHIC_JS_CAP {
        failed.push(format!(
            "d_mean {:.6} nats exceeds catastrophic cap {CATASTROPHIC_JS_CAP}",
            metrics.d_mean
        ));
    } else if metrics.d_mean > calibrated_mean {
        failed.push(format!(
            "d_mean {:.6} nats exceeds calibrated bound {:.6} (alpha={} * max(eps_nat_mean={:.6}, \
             {EPS_MIN_NATS}))",
            metrics.d_mean, calibrated_mean, tolerance, metrics.eps_nat_mean
        ));
    }

    match failed.is_empty() {
        true => Verdict::Admitted,
        false => Verdict::Refused(failed.join("; ")),
    }
}

/// Largest absolute difference of `candidate` from `reference` relative to the largest magnitude
/// of `reference`. Used only for telemetry and diagnostics.
#[cfg(test)]
pub(crate) fn relative_diff(reference: &[f32], candidate: &[f32]) -> f64 {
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

/// Larger of two differences, propagating `NaN`.
pub(crate) fn combine(one: f64, other: f64) -> f64 {
    if one.is_nan() || other.is_nan() {
        f64::NAN
    } else {
        one.max(other)
    }
}

/// The `k` tokens with the largest finite logits, descending.
pub(crate) fn top_tokens(logits: &[f32], k: usize) -> Vec<u32> {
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

/// Collects the argmax token and top-[`AGREEMENT_TOP`] tokens of every scored step of the first
/// logit-computing suite, for `Model::forward` agreement probes.
pub(crate) fn agreement<'a>(
    mut suites: impl Iterator<Item = &'a SuiteOutputs>,
) -> (Vec<u32>, Vec<Vec<u32>>) {
    let Some(suite) = suites.next() else {
        return (Vec::new(), Vec::new());
    };
    let mut chosen = Vec::new();
    let mut rows: Vec<&[f32]> = Vec::new();
    for step in suite.steps.iter().filter(|step| step.scored) {
        chosen.extend_from_slice(&step.chosen);
        let width = step.logits.len() / step.rows.max(1);
        if width > 0 {
            rows.extend(step.logits.chunks_exact(width));
        }
    }
    let total_elements: usize = rows.iter().map(|row| row.len()).sum();
    let threads = if total_elements < 65_536 || rows.len() <= 1 {
        1
    } else {
        std::thread::available_parallelism()
            .map_or(1, std::num::NonZeroUsize::get)
            .clamp(1, 16)
            .min(rows.len())
    };
    let candidates = if threads <= 1 {
        rows.iter()
            .map(|row| top_tokens(row, AGREEMENT_TOP))
            .collect()
    } else {
        let chunk_size = rows.len().div_ceil(threads);
        let chunks: Vec<Vec<Vec<u32>>> = std::thread::scope(|scope| {
            let handles: Vec<_> = rows
                .chunks(chunk_size)
                .map(|chunk| {
                    scope.spawn(move || {
                        chunk
                            .iter()
                            .map(|row| top_tokens(row, AGREEMENT_TOP))
                            .collect::<Vec<_>>()
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|handle| match handle.join() {
                    Ok(rows) => rows,
                    Err(payload) => std::panic::resume_unwind(payload),
                })
                .collect()
        });
        let mut flat = Vec::with_capacity(rows.len());
        for part in chunks {
            flat.extend(part);
        }
        flat
    };
    (chosen, candidates)
}

//! Sanitizer replay execution, async page-locked DMA readback, teacher-forcing, and output
//! projection for `B/2 + B/2` self-calibration and cross-epoch row-prefix comparisons.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{Context as _, Result, anyhow};
use half::{bf16, f16};
use platform::{PinnedBuffer, Stream};
use tensor::{DType, Tensor};

use crate::runner::Forward;
use crate::runner::buckets::Bucket;
use crate::runner::step;
use crate::storage::allocation::Storage;
use crate::storage::pool::{KvStorage, PageTable};

use super::super::group::Peers;
use super::super::numeric_gate::CalibrationBaseline;
#[cfg(test)]
use super::super::numeric_gate::{GateMetrics, GateTally, Verdict, evaluate_gate};
use super::super::poison::{POISON_WORD, PoisonLayout, PoisonTampering, verify_poison_slice};
use super::super::progress::Watch;
#[cfg(test)]
use super::super::replay::CalibratedPlan;
use super::super::replay::{
    ReplayBatch, ReplayPlan, ReplayShape, ReplayStep, StepOutputs, SuiteOutputs,
};
use super::super::turnstile::{RankGang, TurnstileClient};
use super::candidate::Candidate;
use super::rank::{GoldenRank, PinnedReadback, reset_region, spawn_rank};

pub(super) type RankSuiteResult = (Option<SuiteOutputs>, Option<PoisonTampering>);

/// Immutable parameters describing one replay suite pass across all sanitizer ranks.
#[derive(Clone, Copy)]
pub(super) struct ReplayRun {
    pub(super) phase: &'static str,
    pub(super) verify_poison: bool,
}

/// Runs `plan` across all local ranks, defaulting teacher-forcing to each rank's pinned
/// `golden_outputs` when verifying candidates or to `forced` on ranks that compute logits.
pub(super) fn run_replay_suites(
    ranks: &mut [GoldenRank],
    candidates: Option<&mut [Candidate]>,
    plan: &ReplayPlan,
    forced: Option<&SuiteOutputs>,
    run: ReplayRun,
    turnstile: Option<(&TurnstileClient, Duration)>,
    peers: &Peers,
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
        run,
        turnstile,
        peers,
    )
}

/// Runs `plan` in parallel across all local ranks with per-rank teacher-forcing references.
pub(super) fn run_replay_suites_with_forced(
    ranks: &mut [GoldenRank],
    candidates: Option<&mut [Candidate]>,
    plan: &ReplayPlan,
    forced_per_rank: &[Option<SuiteOutputs>],
    run: ReplayRun,
    turnstile: Option<(&TurnstileClient, Duration)>,
    peers: &Peers,
) -> Result<Vec<RankSuiteResult>> {
    let mut candidate_iter = candidates.map(|slice| slice.iter_mut());
    let gang = (turnstile.is_some() || peers.spans_hosts()).then(|| {
        let (client, timeout) = match turnstile {
            Some((client, timeout)) => (Some(client), timeout),
            None => (None, Duration::ZERO),
        };
        RankGang::new(ranks.len(), client, Some(peers), timeout)
    });

    std::thread::scope(|scope| {
        let handles: Vec<_> = ranks
            .iter_mut()
            .zip(forced_per_rank.iter())
            .enumerate()
            .map(|(index, (rank, forced))| {
                let candidate = candidate_iter.as_mut().and_then(Iterator::next);
                let gang_ref = gang.as_ref();
                spawn_rank(scope, index, move || {
                    let gang_guard =
                        gang_ref.map(|g| g.guard("sanitizer rank exited replay early"));
                    let outcome = reported(
                        index,
                        run_replay_suite(
                            index,
                            rank,
                            candidate,
                            plan,
                            forced.as_ref(),
                            run,
                            gang_ref,
                        ),
                    );
                    if let Ok((outputs, _)) = &outcome
                        && (outputs.is_some() || plan.steps.len() <= 1)
                        && let Some(guard) = gang_guard
                    {
                        guard.finish();
                    }
                    outcome
                })
            })
            .collect();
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

fn run_replay_suite(
    rank_index: usize,
    rank: &mut GoldenRank,
    candidate: Option<&mut Candidate>,
    plan: &ReplayPlan,
    forced: Option<&SuiteOutputs>,
    run: ReplayRun,
    gang: Option<&RankGang<'_>>,
) -> Result<RankSuiteResult> {
    let (runner, union_owner, region, kernels) = match candidate {
        Some(candidate) => {
            let kernels = Arc::clone(&candidate.kernels);
            match candidate.replacement.as_mut() {
                Some((_, runner, region, _)) => (
                    runner,
                    Some(&mut rank.runner),
                    region.as_ref().map_or(&rank.region, |(region, _)| region),
                    kernels,
                ),
                None => (&mut rank.runner, None, &rank.region, kernels),
            }
        }
        None => (
            &mut rank.runner,
            None,
            &rank.region,
            Arc::clone(&rank.kernels),
        ),
    };
    let mut side = RankSide {
        runner,
        union_owner,
        cache: &rank.cache,
        poison_layout: &rank.poison_layout,
        region,
        tables: &rank.tables,
        stream: &rank.stream,
        readback: &mut rank.readback,
        kernels,
        watch: &rank.watch,
        rank_index,
        phase: run.phase,
        gang,
    };
    let outputs = run_replay_steps(&mut side, plan, forced)?;
    let tampering = if run.verify_poison {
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
    /// When `runner` is a remodeled candidate instance (which shares `regions` but owns no
    /// expert-union `Member`), points at the golden rank's union owner so each shadow step writes
    /// `bucket.capacity` to the transport before launching.
    union_owner: Option<&'a mut step::ModelRunner>,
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
    gang: Option<&'a RankGang<'a>>,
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
        if let Some(gang) = self.gang {
            gang.wait_local_idle()?;
        }
        let active_runs: Vec<(u64, u64)> = self
            .poison_layout
            .active_ranges
            .iter()
            .map(|r| (r.offset, r.bytes))
            .collect();
        service::lock(self.cache).poison_arena(self.stream, POISON_WORD, &active_runs)?;
        reset_region(self.region, self.stream)?;
        self.runner
            .start_probe_slots(&plan.steps[0].columns, &plan.active_slots)?;
        Ok(())
    }

    fn step(&mut self, plan: &ReplayPlan, index: usize) -> Result<Option<StepOutputs>> {
        let step = &plan.steps[index];
        let total = plan.steps.len();
        self.watch
            .step(format!("step {}/{total} ({})", index + 1, step.label));
        let began = Instant::now();
        let bucket = &plan.buckets[step.bucket];
        let rows = bucket.logits() as usize;
        let scored = step.scored;
        let speculates = plan.speculates();
        let tables = self.tables;
        let kernels = Arc::clone(&self.kernels);
        let watch = Arc::clone(self.watch);
        let gpu_began = Instant::now();
        let run_gpu_step = || -> Result<(Option<StagedReadback>, Duration)> {
            let launched = Instant::now();
            match self.union_owner.as_deref_mut() {
                Some(owner) => owner.prepare_shadow_exchange(bucket)?,
                None => self.runner.prepare_shadow_exchange(bucket)?,
            }
            let runner = &*self.runner;
            let readback = &mut *self.readback;
            let staged = Forward::graphs(runner).run_shadow_eager(
                runner,
                bucket,
                (kernels, watch as _),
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
            Ok((staged, launched.elapsed()))
        };
        let (staged, gpu_elapsed) = match self.gang {
            Some(gang) => gang.run_step(self.rank_index, run_gpu_step)?,
            None => run_gpu_step()?,
        };
        let Some(staged) = staged else {
            return Ok(None);
        };
        let outputs =
            decode_probe_readback(self.runner, staged, rows, scored, &step.columns.slots)?;
        if self.rank_index == 0 {
            tracing::info!(
                phase = self.phase,
                step = index + 1,
                total_steps = total,
                label = step.label,
                scored = step.scored,
                gpu_step_ms = gpu_elapsed.as_millis() as u64,
                wait_and_gpu_ms = gpu_began.elapsed().as_millis() as u64,
                elapsed_ms = began.elapsed().as_millis() as u64,
                "sanitizer replay step completed"
            );
        }
        Ok(Some(outputs))
    }

    fn force(&mut self, slot: u32, futures: &[u32]) -> Result<()> {
        if let Some(gang) = self.gang {
            gang.wait_local_idle()?;
        }
        Ok(self.runner.set_probe_futures(slot, futures)?)
    }

    fn force_batch(&mut self, updates: &[(u32, &[u32])]) -> Result<()> {
        if let Some(gang) = self.gang {
            gang.wait_local_idle()?;
        }
        Ok(self.runner.set_probe_futures_batch(updates)?)
    }

    fn verify_poison(&mut self) -> Result<Option<PoisonTampering>> {
        self.watch.phase("verifying PoisonPool bystander integrity");
        if let Some(gang) = self.gang {
            gang.wait_local_idle()?;
        }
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
    // Align teacher-forcing by scored step ordinal so a predecessor reference captured under a
    // different `chunked_prefill_size` (different leading unscored prefill chunk count) still
    // feeds every scored decode/prefill step in exact semantic order.
    let ref_scored = reference.map(SuiteOutputs::scored_steps);
    let mut scored_ordinal = 0_usize;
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
        if step.scored {
            let kept = ref_scored
                .as_ref()
                .and_then(|scored| scored.get(scored_ordinal).copied());
            scored_ordinal += 1;
            if let Some(kept) = kept {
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
        }
        steps.push(outputs);
    }
    Ok((!steps.is_empty()).then_some(SuiteOutputs { steps }))
}

/// Whether `own`, a rank's already-computed free-running `golden_full` suite, differed from
/// `predecessor` at any feeding scored step in a way that [`run_replay_steps`] would teacher-force
/// into a subsequent step. Returns `false` when every next input read by later steps already
/// matches `predecessor`, so [`super::session::Session::succeed`] can compare `own` directly
/// without a redundant second GPU pass.
pub(in crate::process::sanitizer) fn needs_forced_rerun(
    plan: &ReplayPlan,
    predecessor: &SuiteOutputs,
    own: &SuiteOutputs,
) -> bool {
    if own.steps.len() != plan.steps.len()
        || !own
            .steps
            .iter()
            .zip(&plan.steps)
            .all(|(out, step)| out.scored == step.scored)
    {
        return true;
    }
    let plan_scored: Vec<usize> = plan
        .steps
        .iter()
        .enumerate()
        .filter(|(_, step)| step.scored)
        .map(|(index, _)| index)
        .collect();
    let pred_scored = predecessor.scored_steps();
    if pred_scored.len() != plan_scored.len() {
        return true;
    }
    if plan_scored.len() <= 1 {
        return false;
    }
    for (&index, &kept) in plan_scored[..plan_scored.len() - 1]
        .iter()
        .zip(&pred_scored)
    {
        let step = &plan.steps[index];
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

    for (step, out) in full_plan
        .steps
        .iter()
        .filter(|step| step.scored)
        .zip(full_outputs.scored_steps())
    {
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

/// Per-row predecessor output slice extracted from one scored step for
/// [`project_published_row_prefix`]:
/// `(per_position_(chosen, logits), futures, optional_accepted_length)`.
type RowStepProjection<'a> = (Vec<(u32, &'a [f32])>, Vec<u32>, Option<u32>);

/// Projects a predecessor epoch's published `GoldenRef` [`SuiteOutputs`] onto `target_plan` when
/// `target_plan` was built from a strict verbatim row-prefix subset `0..k` of `pred_batch`
/// (preserving every token, seed, and `D = 4` follow-up of those `k` rows verbatim).
///
/// Returns `None` if `pred_batch`'s rebuilt plan does not structurally match `pred_outputs` step
/// for step or if any scored row/step required by `target_plan` is missing from `pred_outputs`, so
/// callers cleanly fall back to `Uncompared` rather than comparing misaligned rows.
pub(in crate::process::sanitizer) fn project_published_row_prefix(
    pred_batch: &ReplayBatch,
    pred_outputs: &SuiteOutputs,
    target_plan: &ReplayPlan,
    shape: &ReplayShape,
    page: u32,
) -> Option<SuiteOutputs> {
    let indices: Vec<usize> = (0..pred_batch.rows.len()).collect();
    let pred_plan =
        ReplayPlan::build_subset(&pred_batch.rows, &indices, shape, page, false).ok()?;
    let pred_plan_scored: Vec<&ReplayStep> =
        pred_plan.steps.iter().filter(|step| step.scored).collect();
    let pred_out_scored = pred_outputs.scored_steps();
    if pred_plan_scored.is_empty() || pred_plan_scored.len() != pred_out_scored.len() {
        return None;
    }

    let mut vocab: Option<usize> = None;
    let mut prefill_rows: BTreeMap<usize, RowStepProjection<'_>> = BTreeMap::new();
    let mut decode_steps: Vec<BTreeMap<usize, RowStepProjection<'_>>> = Vec::new();

    for (step, out) in pred_plan_scored.into_iter().zip(pred_out_scored) {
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

/// Pure-CPU calibration helper mirroring
/// [`super::session::Session::ensure_calibrated_for_publish`]: reuses any already-populated
/// (`rows > 0`) in-session or published baseline without re-running `B/2`, and otherwise executes
/// matched-sample `B/2` self-calibration on `golden` so no published `HSB1` reference ever carries
/// `rows == 0` (`eps_nat = 0.0`).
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

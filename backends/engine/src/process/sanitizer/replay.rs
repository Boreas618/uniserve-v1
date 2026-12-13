//! Real-traffic replay buffer types and deterministic replay plan construction for the sanitizer.
//!
//! The sanitizer never invents synthetic prompts or formula tokens. Every replay plan is built
//! strictly from real [`ReplayBatch`] records captured from serving traffic (filtered by the
//! sanitizer's token budget and the replay shapes the deployment serves).
//!
//! For each real batch of `B` rows, [`CalibratedPlan::build`] constructs, with the rows in the
//! canonical order of their content ([`into_canonical_order`]) so that the plans of a set of rows
//! do not depend on the order its requests arrived in:
//! - A **full-batch plan** (`B` rows): prefix reconstruction, the captured step, and
//!   [`FOLLOWUP_DECODE_STEPS`] teacher-forced follow-up decode steps.
//! - **Matched-sample bisections** ([`Bisection`]) executed on pinned Gen 0 `GoldenRef` to measure
//!   natural floating-point / MoE-routing JSD noise (`eps_nat_max`, `eps_nat_mean`): the batch's
//!   rows re-executed as two half-batches once for each bit of a row index ([`row_bit_halves`])
//!   when `B >= 2`, so every two rows are replayed apart at least once and every row runs at two
//!   positions within a batch when `B >= 3`, or a `T/2 + T/2` real prefill split when `B == 1`.
//!   Every bisection scores each row of the batch once more.
//!
//! The pinned batch of a sanitizer session is the one [`select_fitting_batch`] chooses; the
//! candidate comparison runs on it alone. Self-calibration also runs on the other real batches of
//! the session that [`calibration_batches`] finds replayable in the memory the session already
//! holds, so the natural noise is estimated from every such row of real traffic.

use std::borrow::Cow;
use std::collections::{BTreeMap, HashSet, VecDeque};
#[cfg(test)]
use std::sync::{Condvar, Mutex};
#[cfg(test)]
use std::time::{Duration, Instant};

use anyhow::{Result, bail};
use hlse::sampling::parameters::PARAMETER_COLUMNS;
#[cfg(test)]
pub(crate) use proto::replay::ReplayFilter;
use proto::replay::TARGET_CALIBRATION_ROWS;
pub(crate) use proto::replay::{ReplayBatch, ReplayKind, ReplayRow};
use serde::{Deserialize, Serialize};
use sha2::{Digest as _, Sha256};

use crate::batch::philox::DrawAddress;
use crate::batch::{Columns, Row, Rows, StepMode};
use crate::runner::buckets::Bucket;

/// Number of teacher-forced follow-up decode steps replayed after the captured step.
pub(crate) const FOLLOWUP_DECODE_STEPS: usize = 4;

/// Context length reached through the captured step (excluding follow-up decode steps).
pub(crate) fn captured_len(row: &ReplayRow) -> usize {
    row.prefix_tokens.len() + row.step_tokens.len()
}

/// Content digest of a [`ReplayBatch`]'s exact token sequences and kinds, used to verify
/// cross-epoch sanitizer references were computed on identical real inputs.
pub(crate) fn batch_digest(batch: &ReplayBatch) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update((batch.rows.len() as u64).to_le_bytes());
    for row in &batch.rows {
        hash_row(&mut hasher, row);
    }
    hasher.finalize().into()
}

/// Feeds what a replay of `row` computes from into `hasher`: its kind and its prefix, step and
/// follow-up tokens, each sequence preceded by its length. A row's request identity and sampling
/// seed are not fed, because a replay runs greedily on the tokens alone.
fn hash_row(hasher: &mut Sha256, row: &ReplayRow) {
    hasher.update([match row.kind {
        ReplayKind::Prefill => 0,
        ReplayKind::Decode => 1,
    }]);
    for slice in [&row.prefix_tokens, &row.step_tokens, &row.followup_tokens] {
        hasher.update((slice.len() as u64).to_le_bytes());
        for &token in slice {
            hasher.update(token.to_le_bytes());
        }
    }
}

/// Counts how many distinct replay contents `(kind, prefix, step, followup)` exist in `batch`,
/// ignoring request IDs and sampling seeds (which do not affect greedy replay).
pub(crate) fn distinct_content_rows(batch: &ReplayBatch) -> usize {
    let mut seen: HashSet<[u8; 32]> = HashSet::with_capacity(batch.rows.len());
    for row in &batch.rows {
        let mut hasher = Sha256::new();
        hash_row(&mut hasher, row);
        seen.insert(hasher.finalize().into());
    }
    seen.len()
}

/// Puts `rows` in the canonical order of their content: ascending by the SHA-256 digest of what
/// a replay of each row computes from ([`hash_row`]).
///
/// A replay's numerics depend on where each row sits: the rows of a batched prefill are packed
/// into chunks of the prefill size in row order, so the order decides where a row's tokens are
/// split, which rows share a step, and the position of each row in every step. The order in
/// which serving recorded the rows is the order requests happened to arrive in, so replaying in
/// it would make the calibrated bound, and with it the verdict, depend on arrival order. In
/// the canonical order the same rows give the same plans, whatever order they arrived in.
///
/// The sort is stable. Rows of equal digest carry the same replay content, so their relative
/// order changes no plan.
fn into_canonical_order(rows: &mut [ReplayRow]) {
    rows.sort_by_cached_key(|row| {
        let mut hasher = Sha256::new();
        hash_row(&mut hasher, row);
        <[u8; 32]>::from(hasher.finalize())
    });
}

/// Pure host-RAM bounded ring buffer of real serving batches used by unit/behavioral tests
/// (in production serving, the sole `ReplayBuffer` lives on the daemon leader).
#[cfg(test)]
pub(crate) struct ReplayRing {
    max_host_bytes: usize,
    state: Mutex<RingState>,
    changed: Condvar,
    waiter_entered: Condvar,
}

#[cfg(test)]
#[derive(Default)]
struct RingState {
    batches: VecDeque<ReplayBatch>,
    host_bytes: usize,
    next_seq: u64,
    waiters: usize,
}

#[cfg(test)]
impl ReplayRing {
    /// Creates an empty pure-host-RAM ring bounded by `max_host_bytes`.
    pub(crate) fn new(max_host_bytes: usize) -> Self {
        Self {
            max_host_bytes: max_host_bytes.max(1),
            state: Mutex::new(RingState::default()),
            changed: Condvar::new(),
            waiter_entered: Condvar::new(),
        }
    }

    /// Blocks until at least one caller is actively parked inside [`Self::snapshot_or_wait`].
    pub(crate) fn wait_for_waiter(&self) {
        let state = service::lock(&self.state);
        drop(
            self.waiter_entered
                .wait_while(state, |s| s.waiters == 0)
                .unwrap_or_else(std::sync::PoisonError::into_inner),
        );
    }

    /// Records a real serving batch into host RAM, evicting oldest entries if needed to stay
    /// within `max_host_bytes`. Empty batches are ignored.
    pub(crate) fn record_batch(&self, rows: Vec<ReplayRow>) -> Option<u64> {
        let rows: Vec<ReplayRow> = rows
            .into_iter()
            .filter(|row| !row.step_tokens.is_empty() || !row.prefix_tokens.is_empty())
            .collect();
        if rows.is_empty() {
            return None;
        }
        let mut state = service::lock(&self.state);
        state.next_seq += 1;
        let seq = state.next_seq;
        let batch = ReplayBatch { seq, rows };
        let bytes = batch.host_bytes();
        while state.host_bytes + bytes > self.max_host_bytes && !state.batches.is_empty() {
            if let Some(evicted) = state.batches.pop_front() {
                state.host_bytes = state.host_bytes.saturating_sub(evicted.host_bytes());
            }
        }
        state.host_bytes += bytes;
        state.batches.push_back(batch);
        drop(state);
        self.changed.notify_all();
        Some(seq)
    }

    /// Current host-RAM footprint of retained batches in bytes.
    pub(crate) fn host_bytes(&self) -> usize {
        service::lock(&self.state).host_bytes
    }

    /// Snapshots matching real batches from most recent to oldest, preferring multi-row batches
    /// (`rows.len() >= 2`) for `B/2 + B/2` half-batch self-calibration and falling back to
    /// single-row batches when only c=1 or warmup traffic exists.
    pub(crate) fn snapshot(&self, filter: &ReplayFilter) -> Vec<ReplayBatch> {
        let state = service::lock(&self.state);
        filter_batches(state.batches.iter().rev(), filter)
    }

    /// Returns at least one real batch matching `filter`, waiting up to `timeout` when the buffer
    /// is empty. Never synthesizes fallback batches.
    pub(crate) fn snapshot_or_wait(
        &self,
        filter: &ReplayFilter,
        timeout: Duration,
    ) -> Result<Vec<ReplayBatch>> {
        let deadline = Instant::now() + timeout;
        let mut state = service::lock(&self.state);
        loop {
            let matching = filter_batches(state.batches.iter().rev(), filter);
            if !matching.is_empty() {
                return Ok(matching);
            }
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                bail!(
                    "sanitizer timed out after {}s waiting for a real request in ReplayBuffer \
                     (send a real warmup request before triggering an idle update)",
                    timeout.as_secs()
                );
            }
            state.waiters += 1;
            self.waiter_entered.notify_all();
            let (mut next, _) = self
                .changed
                .wait_timeout(state, left)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            next.waiters -= 1;
            state = next;
        }
    }
}

/// Filters candidate real batches according to `filter`, preferring multi-row batches (`B >= 2`)
/// first so `B/2 + B/2` self-calibration splits real concurrent rows whenever available.
#[cfg(test)]
pub(crate) fn filter_batches<'a>(
    batches: impl IntoIterator<Item = &'a ReplayBatch>,
    filter: &ReplayFilter,
) -> Vec<ReplayBatch> {
    if filter.max_batches == 0 || filter.max_total_tokens == 0 {
        return Vec::new();
    }
    let mut multi_row = Vec::new();
    let mut single_row = Vec::new();

    for batch in batches {
        let rows: Vec<ReplayRow> = batch
            .rows
            .iter()
            .filter(|row| !(filter.exclude_multimodal && row.has_multimodal))
            .filter(|row| captured_len(row) > 0)
            .filter(|row| {
                filter
                    .max_row_tokens
                    .is_none_or(|limit| row.total_tokens() <= limit)
            })
            .cloned()
            .collect();
        if rows.is_empty() {
            continue;
        }
        // Keep the largest prefix of real rows that fits inside `max_total_tokens`.
        let mut kept = Vec::new();
        let mut tokens = 0_usize;
        for row in rows {
            let row_tokens = row.total_tokens();
            if tokens + row_tokens <= filter.max_total_tokens {
                tokens += row_tokens;
                kept.push(row);
            }
        }
        if kept.is_empty() {
            continue;
        }
        let filtered = ReplayBatch {
            seq: batch.seq,
            rows: kept,
        };
        if filtered.rows.len() >= 2 {
            multi_row.push(filtered);
        } else {
            single_row.push(filtered);
        }
    }

    let mut selected = Vec::with_capacity(filter.max_batches);
    for batch in multi_row.into_iter().chain(single_row) {
        if selected.len() >= filter.max_batches {
            break;
        }
        selected.push(batch);
    }
    selected
}

/// Deployment runner shape parameters that govern how real replay batches map onto buckets and
/// columns.
#[derive(Clone, Debug)]
pub(crate) struct ReplayShape {
    pub(crate) max_model_len: u32,
    pub(crate) prefill: Cow<'static, str>,
    pub(crate) decode: Cow<'static, str>,
    /// Maximum rows a decode bucket of the deployment can execute in one step.
    pub(crate) decode_rows: u32,
    /// Draft tokens carried per verification step (`0` when speculative decoding is disabled).
    pub(crate) drafts: u32,
    /// Maximum tokens fed per prefill chunk.
    pub(crate) max_prefill_chunk: u32,
    /// Model vocabulary size for token-id bounds validation.
    pub(crate) vocabulary: u32,
    /// Whether the sanitizer ranks form an expert union (`DEP` / disaggregated experts), requiring
    /// every replay bucket to carry its exact per-step exchange capacity.
    pub(crate) expert_union: bool,
    /// Serving deployment's non-join causal-LM buckets (`ModelRunner::buckets()`) sorted ascending
    /// by `(tokens, rows, capacity)`. When non-empty, replay steps snap to the smallest fitting
    /// serving bucket (bounded by `chunk_size` for prefill) so Gen 0 golden replay hits 100% of
    /// serving's already-loaded `KernelCatalog` with zero extra compiles or `cuLibraryLoadData`.
    pub(crate) serving_buckets: Vec<Bucket>,
}

impl ReplayShape {
    /// Effective decode stride (`1` without speculation, `1 + drafts` with speculation).
    pub(crate) fn stride(&self) -> u32 {
        self.drafts.saturating_add(1)
    }

    /// Maximum single-row token length (`prefix + step`) that still leaves room for
    /// [`FOLLOWUP_DECODE_STEPS`] follow-up decode steps within `max_model_len`.
    pub(crate) fn max_captured_row_len(&self) -> u32 {
        let followup_tokens = (FOLLOWUP_DECODE_STEPS as u32).saturating_mul(self.stride());
        self.max_model_len.saturating_sub(followup_tokens).max(1)
    }

    /// Maximum prefill chunk length used during prefix reconstruction.
    pub(crate) fn chunk_size(&self) -> u32 {
        self.max_prefill_chunk.max(1)
    }
}

/// Outputs captured from one executed replay step on the host.
#[derive(Clone, Default, Debug, Serialize, Deserialize)]
pub(crate) struct StepOutputs {
    /// Number of logits rows produced by this step.
    pub(crate) rows: usize,
    /// Argmax chosen token per logits row.
    pub(crate) chosen: Vec<u32>,
    /// Row-major logits `[rows, vocabulary]` in f32.
    pub(crate) logits: Vec<f32>,
    /// Per-slot next inputs (`[chosen_token, draft_1, ...]`) when speculating.
    pub(crate) futures: Vec<Vec<u32>>,
    /// Per-slot committed cache length after the step.
    pub(crate) lengths: Vec<u32>,
    /// Whether this step is scored by `NumericGate` (false for prefix-reconstruction chunks,
    /// true for the captured step and all [`FOLLOWUP_DECODE_STEPS`] follow-up decode steps).
    pub(crate) scored: bool,
    /// What each logits row predicts, one entry per row in logits row order. Empty in a reference
    /// published by a build that did not record places, which `NumericGate` then aligns with the
    /// candidate by scored step order.
    #[serde(default)]
    pub(crate) places: Vec<RowPlace>,
    /// The input token of each logits row (the token fed at `places[row].position - 1`), with
    /// which a later replay teacher-forced onto these outputs feeds the same token at the same
    /// position. Empty exactly when `places` is.
    #[serde(default)]
    pub(crate) inputs: Vec<u32>,
}

impl StepOutputs {
    /// `(slot, position) -> token` for every row this step placed: the token the replay fed at
    /// that position of that slot. `None` when the step records no places for its rows.
    fn fed(&self) -> Option<impl Iterator<Item = ((u32, u32), u32)> + '_> {
        let placed = self.places.len() == self.rows && self.inputs.len() == self.rows;
        placed.then(|| {
            self.places
                .iter()
                .zip(&self.inputs)
                .map(|(place, &token)| ((place.slot, place.position.saturating_sub(1)), token))
        })
    }
}

/// What one logits row of a replay step predicts: the token at `position` of `slot`'s sequence,
/// conditioned on the tokens that `context` digests.
///
/// Two rows of equal places computed the same prediction from the same inputs, whatever replay
/// step structure produced them, so `NumericGate` pairs the rows of replays whose speculative
/// stride or prefill chunking differ by place instead of by step order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct RowPlace {
    /// 1-based replay slot whose sequence the row continues.
    pub(crate) slot: u32,
    /// Absolute position of the token that the row's logits predict: the row's input position
    /// plus one.
    pub(crate) position: u32,
    /// Digest of every input the row is conditioned on: the slot's tokens fed at positions
    /// `0..position` (in a verification step, the drafts before the row included), together with
    /// the commit length of every earlier verification step that rejected a draft of the slot.
    pub(crate) context: u64,
}

/// Outputs of every executed step in one replay plan on one rank.
#[derive(Clone, Default, Debug, Serialize, Deserialize)]
pub(crate) struct SuiteOutputs {
    pub(crate) steps: Vec<StepOutputs>,
}

impl SuiteOutputs {
    /// Scored step outputs in execution order, independent of how many leading unscored prefill
    /// chunks preceded them under a given `chunked_prefill_size`.
    pub(crate) fn scored_steps(&self) -> Vec<&StepOutputs> {
        self.steps.iter().filter(|step| step.scored).collect()
    }

    /// The token this replay fed at each `(slot, position)` where one of its logits rows takes
    /// its input, across every step. `None` when a step that emitted rows records no places for
    /// them (a reference published by a build that recorded none, or a forcing skeleton).
    pub(crate) fn fed_tokens(&self) -> Option<BTreeMap<(u32, u32), u32>> {
        let mut tokens = BTreeMap::new();
        for step in self.steps.iter().filter(|step| step.rows > 0) {
            tokens.extend(step.fed()?);
        }
        (!tokens.is_empty()).then_some(tokens)
    }
}

/// One executable step in a [`ReplayPlan`].
#[derive(Clone, Debug)]
pub(crate) struct ReplayStep {
    pub(crate) label: String,
    pub(crate) bucket: usize,
    pub(crate) columns: Columns,
    /// Whether this step's logits participate in `NumericGate` scoring.
    pub(crate) scored: bool,
    /// Explicit `(slot, tokens)` forced into device `Slots::future` immediately before this step
    /// runs (used to inject captured real decode `step_tokens` or recorded `followup_tokens`).
    pub(crate) force_before: Vec<(u32, Vec<u32>)>,
    /// Logical batch row index (`0..B`) for each logits row emitted by this step, allowing
    /// half-batch outputs to reassemble in exact `0..B` order for matched-sample calibration.
    pub(crate) logical_rows: Vec<usize>,
}

impl ReplayStep {
    /// Number of active (unpadded) logits rows emitted by this step, matching
    /// `queue_probe_readback`'s slice of the bucket's leading active rows (never the padded
    /// `bucket.logits()` capacity when aligned onto a larger serving bucket).
    pub(crate) fn active_logits_rows(&self, bucket: &Bucket) -> usize {
        match bucket.is_decode() {
            true => self.columns.rows.calls.len() * (bucket.stride() as usize),
            false => self.columns.rows.rows(),
        }
    }

    /// The input token of each logits row produced by this step, in logits row order, as `(slot,
    /// token)` where `token` indexes the step's token columns (`columns.input_ids` and
    /// `columns.rows.positions`): every token of a decode or verification step, and the last token
    /// of each prefill row.
    pub(crate) fn logits_inputs(&self, bucket: &Bucket) -> Vec<(u32, usize)> {
        let rows = &self.columns.rows;
        let offset = |row: u32| rows.query_offsets[row as usize] as usize;
        let decode = bucket.is_decode();
        rows.calls
            .iter()
            .flat_map(|call| {
                let tokens: Vec<usize> = match decode {
                    true => (offset(call.rows.start)..offset(call.rows.end)).collect(),
                    // A prefill row emits its logits on its last token; a plan has no empty row.
                    false => call.rows.clone().map(|row| offset(row + 1) - 1).collect(),
                };
                tokens.into_iter().map(move |token| (call.slot, token))
            })
            .collect()
    }

    /// The slot owning each logits row produced by this step.
    pub(crate) fn logits_slots(&self, bucket: &Bucket) -> Vec<u32> {
        let rows = &self.columns.rows;
        rows.calls
            .iter()
            .flat_map(|call| {
                let offset = |row: u32| rows.query_offsets[row as usize] as usize;
                let tokens: usize = match bucket.is_decode() {
                    true => offset(call.rows.end) - offset(call.rows.start),
                    false => call.rows.len(),
                };
                std::iter::repeat_n(call.slot, tokens)
            })
            .collect()
    }
}

/// A deterministic sequence of steps replaying a real batch (or one half of it).
#[derive(Clone, Debug)]
pub(crate) struct ReplayPlan {
    /// Highest 1-based slot index addressed by this plan (`1..=slots`).
    pub(crate) slots: u32,
    /// Exact 1-based slot IDs active in this plan (`full_row + 1` for each row in the subset),
    /// preserving every row's `PoisonPool` slot and page allocation between the full batch and the
    /// halves of its bisections.
    pub(crate) active_slots: Vec<u32>,
    /// Pages required by each active slot (in `active_slots` order; for `full`, `pages[s - 1]`
    /// for slot `s`).
    pub(crate) pages: Vec<u32>,
    /// Unique buckets required by this plan's steps.
    pub(crate) buckets: Vec<Bucket>,
    /// Ordered steps: prefix reconstruction -> captured step -> [`FOLLOWUP_DECODE_STEPS`]
    /// follow-up decode steps.
    pub(crate) steps: Vec<ReplayStep>,
    /// Maps each 1-based slot `s` (`slot_to_full_row[s - 1]`) back to its original 0-based row
    /// index in the full `B`-row batch.
    pub(crate) slot_to_full_row: Vec<usize>,
}

impl ReplayPlan {
    /// Whether any step verifies speculative drafts (`stride > 1`).
    pub(crate) fn speculates(&self) -> bool {
        self.buckets.iter().any(|bucket| bucket.stride() > 1)
    }

    /// Number of scored steps in this plan (captured step(s) + [`FOLLOWUP_DECODE_STEPS`]
    /// follow-up decodes).
    pub(crate) fn scored_step_count(&self) -> usize {
        self.steps.iter().filter(|step| step.scored).count()
    }

    /// Maps a 1-based step column `slot` back to its 0-based row index in the full `B`-row batch.
    pub(crate) fn slot_full_row(&self, slot: i32) -> Option<usize> {
        usize::try_from(slot)
            .ok()?
            .checked_sub(1)
            .and_then(|idx| self.slot_to_full_row.get(idx).copied())
    }

    /// Builds a replay plan for `rows` (with their original indices in the full batch
    /// `full_row_indices`), executed in the order given: `full_row_indices` need not ascend, and
    /// every row keeps the slot of its full-batch index whatever position it takes in the plan's
    /// steps. When `split_prefill_halves` is true (used only for the matched-sample
    /// self-calibration halves on pinned Gen 0 `GoldenRef`), each multi-token prefix / prefill
    /// sequence is split at `T / 2` into two real chunked-prefill passes so self-calibration
    /// faithfully exercises real chunked-prefill GEMM / attention / recurrent-state FP variance
    /// even when decode batch size stays inside `m`-invariant small-batch kernels (`m <= 8`).
    pub(crate) fn build_subset(
        rows: &[ReplayRow],
        full_row_indices: &[usize],
        shape: &ReplayShape,
        page: u32,
        split_prefill_halves: bool,
    ) -> Result<Self> {
        if rows.is_empty() {
            bail!("cannot build a replay plan from zero real rows");
        }
        if rows.len() != full_row_indices.len() {
            bail!("replay row slice and full-row index mapping lengths differ");
        }
        let max_captured = shape.max_captured_row_len() as usize;
        for (idx, row) in rows.iter().enumerate() {
            if captured_len(row) == 0 {
                bail!("replay row {idx} has zero captured tokens");
            }
            if captured_len(row) > max_captured {
                bail!(
                    "replay row {idx} length {} exceeds max_captured_row_len {max_captured} \
                     (max_model_len {})",
                    captured_len(row),
                    shape.max_model_len
                );
            }
            for &token in row
                .prefix_tokens
                .iter()
                .chain(&row.step_tokens)
                .chain(&row.followup_tokens)
            {
                if shape.vocabulary > 0 && token >= shape.vocabulary {
                    bail!(
                        "replay row {idx} contains token {token} >= vocabulary {}",
                        shape.vocabulary
                    );
                }
            }
        }

        let max_slot = full_row_indices
            .iter()
            .copied()
            .max()
            .map_or(0, |row| row + 1);
        let active_slots: Vec<u32> = full_row_indices
            .iter()
            .map(|&row| (row + 1) as u32)
            .collect();
        let mut builder = ReplayPlanBuilder {
            shape,
            page: page.max(1),
            buckets: Vec::new(),
            steps: Vec::new(),
            lengths: vec![0_u32; max_slot],
        };

        let is_decode_batch = rows.iter().any(|row| row.kind == ReplayKind::Decode);
        let chunk_size = shape.chunk_size() as usize;

        // Stage 1: Reconstruct prefix KV / recurrent state for each row.
        //
        // Every row keeps its original `full` slot ID (`full_row + 1`) inside every half so
        // asymmetric row lengths always address their own `PoisonPool` blocks and page counts
        // (and inactive half slots stay filled with `0x7FC0_0000` NaN).
        //
        // For multi-row batches (`rows.len() >= 2`), pack rows into batched prefill steps so
        // `golden_full` (`B` rows) and the halves of a bisection (`B/2` rows) execute distinct
        // batched prefills. In calibration halves (`split_prefill_halves == true`), also
        // split each row's real prefix/prefill tokens at `T / 2` across two batched passes so
        // real chunked-prefill GEMM / GDN / attention variance is measured even when both `B` and
        // `B/2` fall inside `m`-invariant small-batch decode kernels (`1 <= m <= 8`).
        if rows.len() == 1 {
            let row = &rows[0];
            let full_row = full_row_indices[0];
            let slot = (full_row + 1) as u32;
            match row.kind {
                ReplayKind::Decode => {
                    let prefix = &row.prefix_tokens;
                    if !prefix.is_empty() {
                        builder.push_prefill_chunks(
                            slot,
                            full_row,
                            prefix,
                            chunk_size,
                            split_prefill_halves && prefix.len() >= 2,
                            false,
                        );
                    }
                }
                ReplayKind::Prefill => {
                    if !row.prefix_tokens.is_empty() {
                        builder.push_prefill_chunks(
                            slot,
                            full_row,
                            &row.prefix_tokens,
                            chunk_size,
                            split_prefill_halves && row.prefix_tokens.len() >= 2,
                            false,
                        );
                    }
                    let captured = if row.step_tokens.is_empty() {
                        &row.prefix_tokens
                    } else {
                        &row.step_tokens
                    };
                    if !row.step_tokens.is_empty() {
                        builder.push_prefill_chunks(
                            slot,
                            full_row,
                            captured,
                            chunk_size,
                            split_prefill_halves && captured.len() >= 2,
                            true,
                        );
                    }
                }
            }
        } else {
            // Pack all unscored prefix tokens (`Decode.prefix_tokens` and `Prefill.prefix_tokens`)
            // into batched multi-row prefill steps up to `chunk_size` tokens per step.
            let prefix_items: Vec<(u32, usize, &[u32])> = rows
                .iter()
                .enumerate()
                .filter_map(|(local_idx, row)| {
                    if row.prefix_tokens.is_empty() {
                        None
                    } else {
                        let full_row = full_row_indices[local_idx];
                        Some((
                            (full_row + 1) as u32,
                            full_row,
                            row.prefix_tokens.as_slice(),
                        ))
                    }
                })
                .collect();
            if split_prefill_halves {
                let (first_half, second_half) = split_items_at_half(&prefix_items);
                builder.push_batched_prefill_tokens(&first_half, chunk_size, false);
                builder.push_batched_prefill_tokens(&second_half, chunk_size, false);
            } else {
                builder.push_batched_prefill_tokens(&prefix_items, chunk_size, false);
            }

            // For `ReplayKind::Prefill` rows, feed any captured `step_tokens` with the final chunk
            // of each row scored.
            let captured_items: Vec<(u32, usize, &[u32])> = rows
                .iter()
                .enumerate()
                .filter_map(|(local_idx, row)| {
                    if row.kind == ReplayKind::Prefill && !row.step_tokens.is_empty() {
                        let full_row = full_row_indices[local_idx];
                        Some(((full_row + 1) as u32, full_row, row.step_tokens.as_slice()))
                    } else {
                        None
                    }
                })
                .collect();
            if !captured_items.is_empty() {
                if split_prefill_halves {
                    let (first_half, second_half) = split_items_at_half(&captured_items);
                    builder.push_batched_prefill_tokens(&first_half, chunk_size, false);
                    builder.push_batched_prefill_tokens(&second_half, chunk_size, true);
                } else {
                    builder.push_batched_prefill_tokens(&captured_items, chunk_size, true);
                }
            }
        }

        // Stage 2: Execute the captured batched Decode step when the batch contains Decode rows.
        if is_decode_batch {
            let mut decode_entries = Vec::new();
            let mut force_before = Vec::new();
            let mut decode_full_rows = Vec::new();
            let mut max_stride = 1_u32;

            for (local_idx, row) in rows.iter().enumerate() {
                if row.kind != ReplayKind::Decode {
                    continue;
                }
                let full_row = full_row_indices[local_idx];
                let slot = (full_row + 1) as u32;
                let step_stride = (row.step_tokens.len() as u32).clamp(1, shape.stride());
                max_stride = max_stride.max(step_stride);
                decode_entries.push((slot, builder.lengths[(slot - 1) as usize]));
                force_before.push((slot, row.step_tokens[..step_stride as usize].to_vec()));
                decode_full_rows.push(full_row);
            }
            if !decode_entries.is_empty() {
                // Every row in a batched decode step runs at the step's uniform `max_stride`, so
                // `logical_rows` must emit `max_stride` entries per row to stay 1-to-1 with
                // `active_logits_rows` even when captured `step_tokens` lengths differ across rows.
                let mut logical_rows =
                    Vec::with_capacity(decode_full_rows.len() * max_stride as usize);
                for full_row in decode_full_rows {
                    for _ in 0..max_stride {
                        logical_rows.push(full_row);
                    }
                }
                builder.push_decode_step(
                    "captured decode",
                    &decode_entries,
                    max_stride,
                    force_before,
                    logical_rows,
                    true,
                );
            }
        }

        // Stage 3: Execute `FOLLOWUP_DECODE_STEPS` teacher-forced follow-up decode steps over all
        // rows in the
        // subset.
        let followup_stride = shape.stride();
        for d in 0..FOLLOWUP_DECODE_STEPS {
            let active_entries: Vec<(u32, u32)> = active_slots
                .iter()
                .map(|&slot| (slot, builder.lengths[(slot - 1) as usize]))
                .collect();
            // Stop cleanly if any row would exceed `max_model_len`.
            if active_entries
                .iter()
                .any(|&(_, pos)| pos.saturating_add(followup_stride) > shape.max_model_len)
            {
                break;
            }
            // When not speculating and the real `ReplayRow` already recorded `followup_tokens[d]`,
            // force that exact observed real token before the step (for both GoldenRef and
            // Candidate). Otherwise leave `force_before` empty so GoldenRef chooses greedily and
            // teacher-forces both half-batches and Candidate onto GoldenRef's chosen tokens/drafts.
            let mut force_before = Vec::new();
            if followup_stride == 1 {
                for (local_idx, row) in rows.iter().enumerate() {
                    if let Some(&tok) = row.followup_tokens.get(d) {
                        let slot = active_slots[local_idx];
                        force_before.push((slot, vec![tok]));
                    }
                }
            }
            let mut logical_rows = Vec::with_capacity(rows.len() * followup_stride as usize);
            for &full_row in full_row_indices {
                for _ in 0..followup_stride {
                    logical_rows.push(full_row);
                }
            }
            builder.push_decode_step(
                &format!("followup decode {}", d + 1),
                &active_entries,
                followup_stride,
                force_before,
                logical_rows,
                true,
            );
        }

        let slots = max_slot as u32;
        let pages: Vec<u32> = active_slots
            .iter()
            .map(|&slot| {
                builder.lengths[(slot - 1) as usize]
                    .div_ceil(page.max(1))
                    .max(2)
            })
            .collect();
        Ok(Self {
            slots,
            active_slots,
            pages,
            buckets: builder.buckets,
            steps: builder.steps,
            slot_to_full_row: (0..max_slot).collect(),
        })
    }
}

/// How one [`Bisection`] divides a real batch between its matched-sample half-batches.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BisectionKind {
    /// The rows whose index has bit `bit` clear against the rows whose index has it set
    /// ([`row_bit_halves`]). Bit 0 parts even rows from odd ones; the highest bit parts the low
    /// rows from the high ones.
    RowBit { bit: u32 },
    /// The single row of a one-row batch, re-fed in two prefill passes split at `T / 2` tokens.
    Tokens,
}

/// Progress and log phases of the halves of the row-bit bisections, by bit and half. A batch of
/// more than `2^16` rows is past what a replay shape states; its further bits share one name.
const ROW_BIT_PHASES: [[&str; 2]; 16] = [
    ["golden_row_bit_0_half_0", "golden_row_bit_0_half_1"],
    ["golden_row_bit_1_half_0", "golden_row_bit_1_half_1"],
    ["golden_row_bit_2_half_0", "golden_row_bit_2_half_1"],
    ["golden_row_bit_3_half_0", "golden_row_bit_3_half_1"],
    ["golden_row_bit_4_half_0", "golden_row_bit_4_half_1"],
    ["golden_row_bit_5_half_0", "golden_row_bit_5_half_1"],
    ["golden_row_bit_6_half_0", "golden_row_bit_6_half_1"],
    ["golden_row_bit_7_half_0", "golden_row_bit_7_half_1"],
    ["golden_row_bit_8_half_0", "golden_row_bit_8_half_1"],
    ["golden_row_bit_9_half_0", "golden_row_bit_9_half_1"],
    ["golden_row_bit_10_half_0", "golden_row_bit_10_half_1"],
    ["golden_row_bit_11_half_0", "golden_row_bit_11_half_1"],
    ["golden_row_bit_12_half_0", "golden_row_bit_12_half_1"],
    ["golden_row_bit_13_half_0", "golden_row_bit_13_half_1"],
    ["golden_row_bit_14_half_0", "golden_row_bit_14_half_1"],
    ["golden_row_bit_15_half_0", "golden_row_bit_15_half_1"],
];

impl BisectionKind {
    /// Progress and log phase of half-batch `half` of a bisection of this kind.
    pub(crate) fn phase(self, half: usize) -> &'static str {
        match self {
            Self::RowBit { bit } => ROW_BIT_PHASES
                .get(bit as usize)
                .map_or("golden_row_bit_half", |halves| halves[half.min(1)]),
            Self::Tokens => "golden_token_halves",
        }
    }
}

/// The row divisions a batch of `rows` rows (`rows >= 2`) is calibrated over: for each bit of
/// a row index, the rows with the bit clear against the rows with it set. Each half lists its
/// rows in the order they execute: ascending index for an even bit, descending for an odd one.
///
/// A row's logits vary with the rows it is batched with, so the natural noise of a row is
/// measured by replaying it beside other rows. Two distinct indices differ in some bit, so for
/// every pair of rows one division puts them in different halves: every row is replayed both
/// beside and apart from each other row. `ceil(log2(rows))` divisions are the fewest that part
/// every pair, since `k` divisions tell at most `2^k` rows apart, and that count is the number
/// of bits of the largest index. Every bit below that count has rows on both sides, so no half
/// is empty.
///
/// A row's logits also vary with its position in a step, which decides where a batched prefill
/// splits its tokens and which tile of a kernel computes it. The full batch runs row `i` at
/// position `i`. With `rows >= 3` every row also runs at another position: row `i > 0` runs at
/// position `i / 2` in its bit-0 half, and row 0, first in the full batch and in its bit-0
/// half, runs last in the bit-1 half it shares with row 1. With `rows >= 5` the halves alone
/// already run every row at two positions. A two-row batch has one-row halves, so its row 0
/// runs only at position 0.
pub(crate) fn row_bit_halves(rows: usize) -> Vec<[Vec<usize>; 2]> {
    let bits = match rows {
        0 | 1 => 0,
        _ => usize::BITS - (rows - 1).leading_zeros(),
    };
    (0..bits)
        .map(|bit| {
            let (mut set, mut clear): (Vec<usize>, Vec<usize>) =
                (0..rows).partition(|row| (row >> bit) & 1 == 1);
            if bit % 2 == 1 {
                set.reverse();
                clear.reverse();
            }
            [clear, set]
        })
        .collect()
}

/// One division of a real batch into matched-sample half-batches re-executed on `GoldenRef`.
///
/// Its halves together replay every row of the batch exactly once, so one bisection scores as
/// many logits rows as the full batch does.
#[derive(Clone, Debug)]
pub(crate) struct Bisection {
    pub(crate) kind: BisectionKind,
    /// Two row subsets for a row bisection; one plan for [`BisectionKind::Tokens`].
    pub(crate) halves: Vec<ReplayPlan>,
}

/// The full-batch plan of one real [`ReplayBatch`] and its matched-sample bisections.
#[derive(Clone, Debug)]
pub(crate) struct CalibratedPlan {
    /// The real batch from `ReplayBuffer` this plan replays, with its rows in canonical order.
    pub(crate) batch: ReplayBatch,
    /// Full `B`-row plan executed on `GoldenRef` and on `Candidate`.
    pub(crate) full: ReplayPlan,
    /// Matched-sample perturbation plans executed on `GoldenRef`:
    /// - one [`BisectionKind::RowBit`] for each bit of a row index when `B >= 2`
    ///   ([`row_bit_halves`]), so every two rows are parted by one of them;
    /// - [`BisectionKind::Tokens`] when `B == 1`.
    pub(crate) bisections: Vec<Bisection>,
    /// Union of all buckets across `full` and every half of `bisections`, so `step::ModelRunner`
    /// profiles every bucket needed by both full and half-batch execution.
    pub(crate) all_buckets: Vec<Bucket>,
    /// Number of distinct real requests represented by [`Self::batch`] (excluding placements and
    /// causal-prefix derivations from the same request).
    real_rows: usize,
}

impl CalibratedPlan {
    /// Builds the full-batch plan and the matched-sample bisections of one real `batch`.
    ///
    /// The plan replays the rows in their canonical order ([`into_canonical_order`]), and keeps
    /// the first `shape.decode_rows` of that order when the batch has more, so the plan and the
    /// [`Self::batch`] it publishes depend on the rows alone, not on the order of `batch.rows`.
    ///
    /// A batch of fewer real rows than the natural-noise bound is designed for
    /// ([`TARGET_CALIBRATION_ROWS`]) places its rows again, cycling through them in canonical
    /// order, until it is that wide (or as wide as the deployment's decode steps run): one real
    /// row becomes four placements of it, two rows `A, B` become `A, B, A, B`. Each real row then
    /// runs at several positions within a batch and beside different companions, in the full
    /// batch and in the halves of its divisions, so the natural noise is measured over as many
    /// placed rows as a batch of the design's width gives. [`Self::real_rows`] counts the real
    /// rows apart from their placements.
    pub(crate) fn build(batch: &ReplayBatch, shape: &ReplayShape, page: u32) -> Result<Self> {
        if batch.rows.is_empty() {
            bail!("cannot build a calibrated sanitizer plan from an empty ReplayBatch");
        }
        let max_rows = shape.decode_rows.max(1) as usize;
        let mut rows = batch.rows.clone();
        into_canonical_order(&mut rows);
        rows.truncate(max_rows);
        let width = TARGET_CALIBRATION_ROWS.min(max_rows);
        if rows.len() < width {
            rows = rows.iter().cycle().take(width).cloned().collect();
        }
        let batch = ReplayBatch {
            seq: batch.seq,
            rows,
        };
        let b = batch.rows.len();
        let full_indices: Vec<usize> = (0..b).collect();
        let full = ReplayPlan::build_subset(&batch.rows, &full_indices, shape, page, false)?;

        // Every half enables `T/2 + T/2` chunked-prefill splitting so a half can never duplicate
        // `full`'s first `chunk_size` prefill step and self-calibration exercises real
        // chunked-prefill GEMM / attention / recurrent-state variance even when decode rows stay
        // inside `m`-invariant small-batch kernels (`m <= 8`).
        let half = |indices: &[usize]| -> Result<ReplayPlan> {
            let rows: Vec<ReplayRow> = indices.iter().map(|&row| batch.rows[row].clone()).collect();
            ReplayPlan::build_subset(&rows, indices, shape, page, true)
        };
        let bisections = if b >= 2 {
            row_bit_halves(b)
                .iter()
                .zip(0_u32..)
                .map(|(parts, bit)| {
                    Ok(Bisection {
                        kind: BisectionKind::RowBit { bit },
                        halves: vec![half(&parts[0])?, half(&parts[1])?],
                    })
                })
                .collect::<Result<Vec<_>>>()?
        } else {
            vec![Bisection {
                kind: BisectionKind::Tokens,
                halves: vec![half(&full_indices)?],
            }]
        };

        let mut all_buckets = full.buckets.clone();
        for half in bisections.iter().flat_map(|bisection| &bisection.halves) {
            for bucket in &half.buckets {
                if !all_buckets.contains(bucket) {
                    all_buckets.push(bucket.clone());
                }
            }
        }

        let real_rows = batch
            .rows
            .iter()
            .enumerate()
            .filter(|&(index, row)| !batch.rows[..index].contains(row))
            .count();

        Ok(Self {
            batch,
            full,
            bisections,
            all_buckets,
            real_rows,
        })
    }

    /// The real rows (requests) this plan replays: the distinct rows of [`Self::batch`], so a row
    /// placed several times to reach the design width ([`Self::build`]) or expanded into causal
    /// prefixes for calibration counts once, while two real requests count twice even when their
    /// tokens agree.
    pub(crate) fn real_rows(&self) -> usize {
        self.real_rows
    }

    fn with_real_rows(mut self, real_rows: usize) -> Self {
        self.real_rows = real_rows;
        self
    }

    /// Reassembles the scored logits rows produced by the halves of `bisection` (one of
    /// [`Self::bisections`]) into a single [`SuiteOutputs`] aligned 1-to-1 with [`Self::full`]'s
    /// scored steps and row order `0..B`.
    ///
    /// Returns `None` if any half output is missing or mismatched in row count.
    pub(crate) fn reassemble(
        &self,
        bisection: &Bisection,
        half_outputs: &[Option<SuiteOutputs>],
    ) -> Option<SuiteOutputs> {
        if half_outputs.len() != bisection.halves.len() {
            return None;
        }
        let unwrapped: Vec<&SuiteOutputs> = half_outputs
            .iter()
            .map(Option::as_ref)
            .collect::<Option<Vec<_>>>()?;

        // Token bisection of a single row: 1-to-1 scored steps directly from its one plan.
        if bisection.kind == BisectionKind::Tokens {
            let split_plan = &bisection.halves[0];
            let split_out = unwrapped[0];
            let full_scored_count = self.full.scored_step_count();
            let split_scored: Vec<&StepOutputs> = split_plan
                .steps
                .iter()
                .zip(&split_out.steps)
                .filter(|(step, _)| step.scored)
                .map(|(_, out)| out)
                .collect();
            if split_scored.len() != full_scored_count {
                return None;
            }
            let mut assembled = Vec::with_capacity(self.full.steps.len());
            let mut cursor = 0;
            for step in &self.full.steps {
                if step.scored {
                    assembled.push(split_scored[cursor].clone());
                    cursor += 1;
                } else {
                    assembled.push(StepOutputs::default());
                }
            }
            return Some(SuiteOutputs { steps: assembled });
        }

        // Row bisection (`B >= 2`): each scored step of `full` receives its rows from the two
        // halves, placed at the exact row positions matching `full`'s `logical_rows` and exact
        // per-slot `futures`/`lengths` matching `step.columns.slots` (so speculative
        // accepted-length divergence filtering matches the `B == 1` path).
        let mut assembled = Vec::with_capacity(self.full.steps.len());

        // Collect all scored rows and per-slot speculative state from each half, grouped into:
        // - per-row captured prefill outputs (for `Prefill` rows)
        // - batched captured decode + `FOLLOWUP_DECODE_STEPS` follow-up decode outputs (by decode
        //   step ordinal).
        // Each scored row is kept as `(logits, chosen, place)`, where `place` is the row's place
        // and input token, `None` for outputs that record no places (the reassembled step then
        // records none either).
        type RowOut = (Vec<f32>, u32, Option<(RowPlace, u32)>);
        let mut prefill_by_row: Vec<Option<RowOut>> = vec![None; self.batch.rows.len()];
        let mut prefill_futures_by_row: Vec<Option<Vec<u32>>> = vec![None; self.batch.rows.len()];
        let mut prefill_lengths_by_row: Vec<Option<u32>> = vec![None; self.batch.rows.len()];
        let mut decode_steps_by_ordinal: Vec<Vec<(usize, RowOut)>> = Vec::new();
        let mut decode_futures_by_ordinal: Vec<BTreeMap<usize, Vec<u32>>> = Vec::new();
        let mut decode_lengths_by_ordinal: Vec<BTreeMap<usize, u32>> = Vec::new();

        for (half_plan, half_out) in bisection.halves.iter().zip(&unwrapped) {
            if half_plan.steps.len() != half_out.steps.len() {
                return None;
            }
            let mut decode_ordinal = 0_usize;
            for (step, out) in half_plan.steps.iter().zip(&half_out.steps) {
                if !step.scored {
                    continue;
                }
                let width = out.logits.len() / out.rows.max(1);
                if width == 0 || out.rows != step.logical_rows.len() {
                    return None;
                }
                let is_decode = half_plan.buckets[step.bucket].is_decode();
                if is_decode {
                    if decode_steps_by_ordinal.len() <= decode_ordinal {
                        decode_steps_by_ordinal.push(Vec::new());
                        decode_futures_by_ordinal.push(BTreeMap::new());
                        decode_lengths_by_ordinal.push(BTreeMap::new());
                    }
                    for (local_row, &logical_row) in step.logical_rows.iter().enumerate() {
                        let start = local_row * width;
                        let logits = out.logits[start..start + width].to_vec();
                        let chosen = *out.chosen.get(local_row)?;
                        let place = out
                            .places
                            .get(local_row)
                            .copied()
                            .zip(out.inputs.get(local_row).copied());
                        decode_steps_by_ordinal[decode_ordinal]
                            .push((logical_row, (logits, chosen, place)));
                    }
                    for (slot_pos, &slot) in step.columns.slots.iter().enumerate() {
                        let full_row = half_plan.slot_full_row(slot)?;
                        if let Some(future) = out.futures.get(slot_pos) {
                            decode_futures_by_ordinal[decode_ordinal]
                                .insert(full_row, future.clone());
                        }
                        if let Some(&len) = out.lengths.get(slot_pos) {
                            decode_lengths_by_ordinal[decode_ordinal].insert(full_row, len);
                        }
                    }
                    decode_ordinal += 1;
                } else {
                    for (local_row, &logical_row) in step.logical_rows.iter().enumerate() {
                        let start = local_row * width;
                        let logits = out.logits[start..start + width].to_vec();
                        let chosen = *out.chosen.get(local_row)?;
                        let place = out
                            .places
                            .get(local_row)
                            .copied()
                            .zip(out.inputs.get(local_row).copied());
                        prefill_by_row[logical_row] = Some((logits, chosen, place));
                    }
                    for (slot_pos, &slot) in step.columns.slots.iter().enumerate() {
                        let full_row = half_plan.slot_full_row(slot)?;
                        if let Some(future) = out.futures.get(slot_pos) {
                            *prefill_futures_by_row.get_mut(full_row)? = Some(future.clone());
                        }
                        if let Some(&len) = out.lengths.get(slot_pos) {
                            *prefill_lengths_by_row.get_mut(full_row)? = Some(len);
                        }
                    }
                }
            }
        }

        fn collect_slot_state<'a>(
            plan: &ReplayPlan,
            slots: &[i32],
            mut future_for: impl FnMut(usize) -> Option<&'a [u32]>,
            mut length_for: impl FnMut(usize) -> Option<u32>,
        ) -> Option<(Vec<Vec<u32>>, Vec<u32>)> {
            let mut futures = Vec::with_capacity(slots.len());
            let mut lengths = Vec::with_capacity(slots.len());
            let mut any_futures = false;
            let mut any_lengths = false;
            for &slot in slots {
                let full_row = plan.slot_full_row(slot)?;
                if let Some(future) = future_for(full_row) {
                    if !future.is_empty() {
                        any_futures = true;
                    }
                    futures.push(future.to_vec());
                }
                if let Some(len) = length_for(full_row) {
                    any_lengths = true;
                    lengths.push(len);
                }
            }
            if !any_futures {
                futures.clear();
            } else if futures.len() != slots.len() {
                return None;
            }
            if !any_lengths {
                lengths.clear();
            } else if lengths.len() != slots.len() {
                return None;
            }
            Some((futures, lengths))
        }

        let mut decode_ordinal = 0_usize;
        for step in &self.full.steps {
            if !step.scored {
                assembled.push(StepOutputs::default());
                continue;
            }
            let is_decode = self.full.buckets[step.bucket].is_decode();
            if is_decode {
                let pool = decode_steps_by_ordinal.get(decode_ordinal)?;
                let step_futures = decode_futures_by_ordinal.get(decode_ordinal)?;
                let step_lengths = decode_lengths_by_ordinal.get(decode_ordinal)?;
                decode_ordinal += 1;
                // Reorder rows to match `step.logical_rows` 1-to-1 (handling stride > 1 where
                // the same logical row appears `stride` consecutive times).
                let mut per_row_queues: BTreeMap<usize, VecDeque<&RowOut>> = BTreeMap::new();
                for (logical_row, row) in pool {
                    per_row_queues
                        .entry(*logical_row)
                        .or_default()
                        .push_back(row);
                }
                let mut logits = Vec::new();
                let mut chosen = Vec::with_capacity(step.logical_rows.len());
                let mut places = Some(Vec::with_capacity(step.logical_rows.len()));
                for &logical_row in &step.logical_rows {
                    let (row_logits, tok, place) =
                        per_row_queues.get_mut(&logical_row)?.pop_front()?;
                    logits.extend_from_slice(row_logits);
                    chosen.push(*tok);
                    places = places.zip(*place).map(|(mut places, place)| {
                        places.push(place);
                        places
                    });
                }
                let (futures, lengths) = collect_slot_state(
                    &self.full,
                    &step.columns.slots,
                    |row| step_futures.get(&row).map(Vec::as_slice),
                    |row| step_lengths.get(&row).copied(),
                )?;
                assembled.push(StepOutputs {
                    rows: step.logical_rows.len(),
                    chosen,
                    logits,
                    futures,
                    lengths,
                    scored: true,
                    places: places.as_ref().map_or_else(Vec::new, |rows| {
                        rows.iter().map(|&(place, _)| place).collect()
                    }),
                    inputs: places.map_or_else(Vec::new, |rows| {
                        rows.into_iter().map(|(_, token)| token).collect()
                    }),
                });
            } else {
                let mut logits = Vec::new();
                let mut chosen = Vec::with_capacity(step.logical_rows.len());
                let mut places = Some(Vec::with_capacity(step.logical_rows.len()));
                for &logical_row in &step.logical_rows {
                    let (row_logits, tok, place) = prefill_by_row.get(logical_row)?.as_ref()?;
                    logits.extend_from_slice(row_logits);
                    chosen.push(*tok);
                    places = places.zip(*place).map(|(mut places, place)| {
                        places.push(place);
                        places
                    });
                }
                let (futures, lengths) = collect_slot_state(
                    &self.full,
                    &step.columns.slots,
                    |row| prefill_futures_by_row.get(row).and_then(|v| v.as_deref()),
                    |row| prefill_lengths_by_row.get(row).copied().flatten(),
                )?;
                assembled.push(StepOutputs {
                    rows: step.logical_rows.len(),
                    chosen,
                    logits,
                    futures,
                    lengths,
                    scored: true,
                    places: places.as_ref().map_or_else(Vec::new, |rows| {
                        rows.iter().map(|&(place, _)| place).collect()
                    }),
                    inputs: places.map_or_else(Vec::new, |rows| {
                        rows.into_iter().map(|(_, token)| token).collect()
                    }),
                });
            }
        }

        Some(SuiteOutputs { steps: assembled })
    }
}

/// Returns the decreasing row counts tried when narrowing a batch of `upper` rows to fit
/// `avail_kv_bytes`: `upper`, followed by every descending power of two strictly below `upper`
/// (`..., 8, 4, 2, 1`).
///
/// Using descending powers of two ensures reclaim-and-retry after first-forward driver/cuBLASLt
/// initialization never skips balanced multi-row `B/2 + B/2` sizes such as `4` (`2 + 2`) when
/// narrowing from `5..=7` rows (preventing an unnecessary jump straight to `2` rows (`1 + 1`)
/// whose single-row halves underestimate `eps_nat`), while keeping pre-profiled
/// [`candidate_buckets`] compact because each power-of-two half reuses the next lower entry.
pub(crate) fn shrink_row_counts(upper: usize) -> Vec<usize> {
    if upper == 0 {
        return Vec::new();
    }
    let mut counts = vec![upper];
    if upper > 1 {
        let mut p = 1_usize << (usize::BITS - 1 - (upper - 1).leading_zeros());
        while p >= 1 {
            counts.push(p);
            p >>= 1;
        }
    }
    counts
}

/// Monotonically decreasing power-of-two per-row prefix caps (`< max_len`, `>= max(page, 64)`)
/// tried before halving batch row count `B` when a real batch exceeds
/// `sanitizer_config.replay_tokens`.
///
/// Preserving `B` (for example `B = 4` -> `B/2 = 2` instead of degrading to `B = 2` -> `B/2 = 1`)
/// keeps matched-sample `B/2` self-calibration faithful without synthesizing tokens.
pub(crate) fn shrink_prefix_caps(max_len: usize, page: u32) -> Vec<usize> {
    let min_cap = (page as usize).max(64);
    if max_len <= min_cap {
        return Vec::new();
    }
    let mut caps = Vec::new();
    let mut cap = 1_usize << (usize::BITS - 1 - (max_len - 1).leading_zeros());
    while cap >= min_cap {
        caps.push(cap);
        cap >>= 1;
    }
    caps
}

fn row_trimmable_len(row: &ReplayRow) -> usize {
    match row.kind {
        ReplayKind::Decode => row.prefix_tokens.len(),
        ReplayKind::Prefill => captured_len(row),
    }
}

/// Extracts a contiguous trailing real token window from `row` whose trimmable length is at most
/// `cap`, preserving `kind`, exact `step_tokens` and `followup_tokens` (for `Decode`), and the
/// prompt's trailing question / chat turn boundary (for `Prefill`) without synthesizing tokens or
/// introducing a token discontinuity at the captured step.
///
/// Keeping the tail rather than the leading prefix prevents long shared-prefix requests (e.g. 128K
/// document prompts or templated multi-record prompts) from collapsing into identical unfinished
/// leading fragments or severing `<|im_end|><|im_start|>assistant` boundaries.
pub(crate) fn trim_row_to_cap(row: &ReplayRow, cap: usize) -> ReplayRow {
    if row_trimmable_len(row) <= cap {
        return row.clone();
    }

    let (prefix_tokens, step_tokens, followup_tokens) = match row.kind {
        ReplayKind::Decode => {
            let keep_start = row.prefix_tokens.len().saturating_sub(cap);
            (
                row.prefix_tokens[keep_start..].to_vec(),
                row.step_tokens.clone(),
                row.followup_tokens.clone(),
            )
        }
        ReplayKind::Prefill => {
            let captured_total = row.prefix_tokens.len() + row.step_tokens.len();
            let keep_start = captured_total.saturating_sub(cap);
            let mut tail = Vec::with_capacity(cap.min(captured_total));
            if keep_start < row.prefix_tokens.len() {
                tail.extend_from_slice(&row.prefix_tokens[keep_start..]);
                tail.extend_from_slice(&row.step_tokens);
            } else {
                let step_start = keep_start - row.prefix_tokens.len();
                tail.extend_from_slice(&row.step_tokens[step_start..]);
            }
            (Vec::new(), tail, row.followup_tokens.clone())
        }
    };
    ReplayRow {
        request_id: row.request_id,
        prefix_tokens,
        step_tokens,
        followup_tokens,
        seed: row.seed,
        kind: row.kind,
        has_multimodal: row.has_multimodal,
    }
}

fn trim_rows_to_cap(rows: &[ReplayRow], cap: usize) -> Vec<ReplayRow> {
    rows.iter().map(|row| trim_row_to_cap(row, cap)).collect()
}

/// Whether `narrowed` is a strict non-empty verbatim row-prefix subset of `full` (same `seq` and
/// byte-exact rows `0..narrowed.rows.len()`, with zero token modification or synthesis).
pub(crate) fn is_verbatim_row_prefix(narrowed: &ReplayBatch, full: &ReplayBatch) -> bool {
    narrowed.seq == full.seq
        && !narrowed.rows.is_empty()
        && narrowed.rows.len() < full.rows.len()
        && narrowed.rows == full.rows[..narrowed.rows.len()]
}

/// The rows of `batch` a replay plan can be built from under `shape`: text-only rows whose
/// captured length leaves room for the follow-up decode steps and whose tokens the model's
/// vocabulary holds (every token when `shape.vocabulary` is not yet known).
///
/// The rows come in their canonical order ([`into_canonical_order`]). Every selection and
/// narrowing of a batch takes a prefix of these rows, so which rows a sanitizer replays depends
/// on the batch's rows alone, not on the order their requests arrived in.
fn replayable_rows(batch: &ReplayBatch, shape: &ReplayShape) -> Vec<ReplayRow> {
    let max_captured = shape.max_captured_row_len() as usize;
    let mut rows: Vec<ReplayRow> = batch
        .rows
        .iter()
        .filter(|row| !row.has_multimodal)
        .filter(|row| captured_len(row) > 0 && captured_len(row) <= max_captured)
        .filter(|row| {
            shape.vocabulary == 0
                || row
                    .prefix_tokens
                    .iter()
                    .chain(&row.step_tokens)
                    .chain(&row.followup_tokens)
                    .all(|&token| token < shape.vocabulary)
        })
        .cloned()
        .collect();
    into_canonical_order(&mut rows);
    rows
}

/// Every form the replayable `rows` of one real batch may be narrowed to, widest first: at each
/// row count of [`shrink_row_counts`] the verbatim row prefix, then that prefix with its rows
/// trimmed to each cap of [`shrink_prefix_caps`]. Each form consists of real tokens only.
fn narrowed_forms(
    rows: &[ReplayRow],
    max_rows: usize,
    page: u32,
) -> impl Iterator<Item = Vec<ReplayRow>> + '_ {
    shrink_row_counts(rows.len().min(max_rows))
        .into_iter()
        .flat_map(move |count| {
            let slice = &rows[..count];
            let max_len = slice.iter().map(row_trimmable_len).max().unwrap_or(0);
            let trimmed = shrink_prefix_caps(max_len, page)
                .into_iter()
                .map(move |cap| trim_rows_to_cap(slice, cap));
            std::iter::once(slice.to_vec()).chain(trimmed)
        })
}

/// Derives an additional real-token calibration batch from shorter causal prefixes of `batch`'s
/// own served requests when `batch` holds fewer than `TARGET_CALIBRATION_ROWS.min(max_rows)`
/// distinct replay contents (for example, a low-load server that has served only 1–3 distinct
/// requests).
///
/// Every token in every emitted row comes strictly from `batch`'s own real served requests (zero
/// synthetic tokens): the original distinct real rows are kept verbatim, and the remaining slots
/// up to `width` receive evenly spaced shorter causal prefixes (`[0..k]` plus up to
/// [`FOLLOWUP_DECODE_STEPS`] real subsequent tokens from the same request). Returns `None` when
/// `batch` already covers `width` distinct contents, when `width < 2`, or when no non-multimodal
/// row is long enough to yield at least one distinct shorter causal prefix.
fn causal_prefix_calibration_batch(batch: &ReplayBatch, max_rows: usize) -> Option<ReplayBatch> {
    let width = TARGET_CALIBRATION_ROWS.min(max_rows.max(1));
    if width < 2 || batch.rows.is_empty() {
        return None;
    }

    let mut ordered = batch.rows.clone();
    into_canonical_order(&mut ordered);
    let mut seen: HashSet<[u8; 32]> = HashSet::with_capacity(width);
    let mut distinct: Vec<ReplayRow> = Vec::with_capacity(width);
    for row in ordered {
        let mut hasher = Sha256::new();
        hash_row(&mut hasher, &row);
        if seen.insert(hasher.finalize().into()) {
            distinct.push(row);
            if distinct.len() >= width {
                return None;
            }
        }
    }

    let needed = width - distinct.len();
    let sliceable: Vec<usize> = distinct
        .iter()
        .enumerate()
        .filter_map(|(idx, row)| (!row.has_multimodal && captured_len(row) >= 2).then_some(idx))
        .collect();
    if sliceable.is_empty() {
        return None;
    }

    // Distribute needed prefix slots evenly across sliceable real rows so each source contributes
    // evenly spaced causal prefix lengths strictly inside `(0, captured_len(src))`.
    let mut per_source_total = vec![0usize; sliceable.len()];
    for slot in 0..needed {
        per_source_total[slot % sliceable.len()] += 1;
    }
    let mut per_source_rank = vec![0usize; sliceable.len()];
    let original_count = distinct.len();

    for slot in 0..needed {
        let src_pos = slot % sliceable.len();
        per_source_rank[src_pos] += 1;
        let rank = per_source_rank[src_pos];
        let total_for_src = per_source_total[src_pos];
        let src = &distinct[sliceable[src_pos]];
        let cap = captured_len(src);
        let prefix_cap = (cap * (total_for_src + 1 - rank)) / (total_for_src + 1);
        if prefix_cap == 0 || prefix_cap >= cap {
            continue;
        }

        let all_tokens: Vec<u32> = src
            .prefix_tokens
            .iter()
            .chain(&src.step_tokens)
            .chain(&src.followup_tokens)
            .copied()
            .collect();
        let followup_end = prefix_cap
            .saturating_add(FOLLOWUP_DECODE_STEPS)
            .min(all_tokens.len());
        let (prefix_tokens, step_tokens, kind) = match src.kind {
            ReplayKind::Decode if prefix_cap >= 2 => (
                all_tokens[..prefix_cap - 1].to_vec(),
                all_tokens[prefix_cap - 1..prefix_cap].to_vec(),
                ReplayKind::Decode,
            ),
            ReplayKind::Decode | ReplayKind::Prefill => (
                Vec::new(),
                all_tokens[..prefix_cap].to_vec(),
                ReplayKind::Prefill,
            ),
        };
        let derived = ReplayRow {
            request_id: src.request_id,
            prefix_tokens,
            step_tokens,
            followup_tokens: all_tokens[prefix_cap..followup_end].to_vec(),
            seed: src.seed,
            kind,
            has_multimodal: false,
        };
        let mut hasher = Sha256::new();
        hash_row(&mut hasher, &derived);
        if seen.insert(hasher.finalize().into()) {
            distinct.push(derived);
        }
    }

    (distinct.len() > original_count).then_some(ReplayBatch {
        seq: batch.seq,
        rows: distinct,
    })
}

/// Computes the union of buckets and maximum slot count across every form ([`narrowed_forms`]) of
/// every batch that [`select_fitting_batch`] or [`calibration_batches`] can emit, so `load_ranks`
/// profiles every bucket `CalibratedPlan::build` may subsequently run.
pub(crate) fn candidate_buckets(
    batches: &[ReplayBatch],
    shape: &ReplayShape,
    page: u32,
) -> Result<(Vec<Bucket>, u32)> {
    let max_decode_rows = shape.decode_rows.max(1) as usize;
    let mut buckets = Vec::new();
    let mut max_slots = 1_u32;

    let mut record_plan = |sub: &ReplayBatch| -> Result<()> {
        let plan = CalibratedPlan::build(sub, shape, page)?;
        max_slots = max_slots.max(plan.full.slots);
        for bucket in plan.all_buckets {
            if !buckets.contains(&bucket) {
                buckets.push(bucket);
            }
        }
        Ok(())
    };

    for batch in batches {
        let valid_rows = replayable_rows(batch, shape);
        for rows in narrowed_forms(&valid_rows, max_decode_rows, page) {
            let form = ReplayBatch {
                seq: batch.seq,
                rows,
            };
            record_plan(&form)?;
            if let Some(causal) = causal_prefix_calibration_batch(&form, max_decode_rows) {
                record_plan(&causal)?;
            }
        }
    }
    if buckets.is_empty() {
        bail!("no valid real ReplayBatch rows available to profile sanitizer buckets");
    }
    Ok((buckets, max_slots))
}

/// Whether ranks opened for `pinned` already hold the request slots and `PoisonPool` pages that
/// `other` replays in. Every row of a full-batch plan keeps the slot of its row index, so each
/// slot of `other` must exist in `pinned` with at least as many pages.
fn slots_cover(pinned: &ReplayPlan, other: &ReplayPlan) -> bool {
    other.pages.len() <= pinned.pages.len()
        && other
            .pages
            .iter()
            .zip(&pinned.pages)
            .all(|(needed, held)| needed <= held)
}

/// Plans of the real batches that self-calibration replays beside the pinned batch.
///
/// The session's ranks are sized for `pinned` alone and stay as they are: their slots, `PoisonPool`
/// page tables and activation regions are not enlarged for calibration. Every other batch of
/// `batches` therefore joins in its widest form of [`narrowed_forms`] that
/// - keeps the calibrated batches together within `max_replay_tokens`
///   (`sanitizer_config.replay_tokens`),
/// - replays inside the slots and pages of `pinned` ([`slots_cover`]), and
/// - `activations_cover`, the caller's exact check that the ranks' activation memory sized for
///   `pinned.all_buckets` serves the form's buckets.
///
/// A batch none of whose forms qualifies is left out. Batches keep the order of `batches`.
pub(crate) fn calibration_batches(
    batches: &[ReplayBatch],
    pinned: &CalibratedPlan,
    shape: &ReplayShape,
    page: u32,
    max_replay_tokens: usize,
    activations_cover: impl Fn(&CalibratedPlan) -> bool,
) -> Vec<CalibratedPlan> {
    let max_decode_rows = shape.decode_rows.max(1) as usize;
    let mut tokens = pinned.batch.total_tokens();
    let mut plans = Vec::new();

    for batch in batches {
        // The pinned batch is a form of the batch of its own sequence number.
        if batch.seq == pinned.batch.seq {
            continue;
        }
        let left = max_replay_tokens.saturating_sub(tokens);
        let valid_rows = replayable_rows(batch, shape);
        let widest = narrowed_forms(&valid_rows, max_decode_rows, page).find_map(|rows| {
            let form = ReplayBatch {
                seq: batch.seq,
                rows,
            };
            // The plan replays the form's rows as it places them ([`CalibratedPlan::build`]), so
            // the budget holds the placed rows' tokens.
            let plan = CalibratedPlan::build(&form, shape, page).ok()?;
            (plan.batch.total_tokens() <= left
                && slots_cover(&pinned.full, &plan.full)
                && activations_cover(&plan))
            .then_some(plan)
        });

        if let Some(plan) = widest {
            tokens += plan.batch.total_tokens();
            plans.push(plan);
        }
    }

    // When every real batch in the session holds fewer distinct replay contents than the design
    // calibration width (for example, a low-load server that served only 1–3 distinct requests,
    // where cycling one request into `[R, R, R, R]` makes all four B/2 halves identical), append
    // one real-token causal-prefix calibration batch built strictly from `pinned`'s own served
    // tokens so B/2 self-calibration exercises distinct token positions, row lengths, companions,
    // and split-K kernels while still keeping `pinned` untouched as the comparison batch.
    let target_width = TARGET_CALIBRATION_ROWS.min(max_decode_rows);
    let has_diverse_batch = std::iter::once(pinned)
        .chain(&plans)
        .any(|plan| distinct_content_rows(&plan.batch) >= target_width);
    if !has_diverse_batch
        && let Some(causal) = causal_prefix_calibration_batch(&pinned.batch, max_decode_rows)
        && let Ok(plan) = CalibratedPlan::build(&causal, shape, page)
    {
        let plan = plan.with_real_rows(pinned.real_rows());
        let left = max_replay_tokens.saturating_sub(tokens);
        if plan.batch.total_tokens() <= left
            && slots_cover(&pinned.full, &plan.full)
            && activations_cover(&plan)
        {
            plans.push(plan);
        }
    }
    plans
}

/// Budget and narrowing policy for [`select_fitting_batch`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct BatchLimits {
    /// The tokens one replay takes at most (`sanitizer_config.replay_tokens`).
    pub(crate) max_replay_tokens: usize,
    /// When `true` (cross-epoch succession comparing against a predecessor's published
    /// `GoldenRef`), any verbatim row prefix strictly beats prefix trimming so
    /// `is_verbatim_row_prefix` holds and `NumericGate` comparison is preserved.
    pub(crate) prefer_verbatim: bool,
}

/// Selects the widest replayable form of the real `batches` within `limits.max_replay_tokens`
/// and the decode rows the replay shapes serve (`shape.decode_rows`). No device memory budget
/// narrows it: the sanitizer reserves exactly what the selected form takes.
///
/// Prefers batches with larger row counts (`B >= 2` for `B/2 + B/2` self-calibration), trying
/// verbatim rows at each `k` from [`shrink_row_counts`] first (preserving exact `batch_digest`
/// whenever verbatim fits) and then shortening long per-row real prefixes via
/// [`shrink_prefix_caps`] before halving `k` down to smaller row counts; among forms of as many
/// rows, verbatim before trimmed, then the one of fewer tokens. Every emitted candidate matches a
/// pre-profiled bucket from [`candidate_buckets`]. Returns `None` when no real row fits; never
/// fabricates synthetic tokens.
pub(crate) fn select_fitting_batch(
    batches: &[ReplayBatch],
    shape: &ReplayShape,
    page: u32,
    limits: BatchLimits,
) -> Option<ReplayBatch> {
    let BatchLimits {
        max_replay_tokens,
        prefer_verbatim,
    } = limits;
    let page = page.max(1);
    let max_decode_rows = shape.decode_rows.max(1) as usize;

    let fits = |seq: u64, rows: &[ReplayRow]| -> bool {
        if rows.is_empty() || rows.len() > max_decode_rows {
            return false;
        }
        let form = ReplayBatch {
            seq,
            rows: rows.to_vec(),
        };
        // The plan replays the form's rows as it places them ([`CalibratedPlan::build`]), so the
        // budget holds the placed rows' tokens.
        CalibratedPlan::build(&form, shape, page).is_ok_and(|plan| {
            let tokens = plan.batch.total_tokens();
            tokens > 0 && tokens <= max_replay_tokens
        })
    };

    // Track `(batch, trimmed)`:
    // - When `prefer_verbatim` is `false` (initial calibration with no predecessor), prefer more
    //   rows `k`, then verbatim over trimmed, then fewer tokens.
    // - When `prefer_verbatim` is `true` (cross-epoch succession comparing against a predecessor's
    //   published `GoldenRef`), any verbatim row prefix (`trimmed == false`, matching
    //   `is_verbatim_row_prefix`) strictly beats prefix trimming, which would change token streams
    //   and force `Uncompared("rebuilding GoldenRef")`.
    let update_best =
        |slot: &mut Option<(ReplayBatch, bool)>, candidate: ReplayBatch, trimmed: bool| {
            let better = match slot {
                None => true,
                Some((best, best_trimmed)) => {
                    if prefer_verbatim && trimmed != *best_trimmed {
                        !trimmed
                    } else {
                        candidate.rows.len() > best.rows.len()
                            || (candidate.rows.len() == best.rows.len()
                                && (trimmed, candidate.total_tokens())
                                    < (*best_trimmed, best.total_tokens()))
                    }
                }
            };
            if better {
                *slot = Some((candidate, trimmed));
            }
        };
    let mut best_multi: Option<(ReplayBatch, bool)> = None;
    let mut fallback_single: Option<(ReplayBatch, bool)> = None;

    for batch in batches {
        let valid_rows = replayable_rows(batch, shape);
        if valid_rows.is_empty() {
            continue;
        }
        let upper = valid_rows.len().min(max_decode_rows);
        // At each `k` of the pre-profiled `shrink_row_counts(upper)` schedule, try verbatim rows
        // first so cross-epoch `batch_digest` / `is_verbatim_row_prefix` matches whenever it fits;
        // when `prefer_verbatim` is `true`, keep descending `k` if only a trimmed candidate fit at
        // the current `k` so a smaller verbatim row prefix can still win.
        for k in shrink_row_counts(upper) {
            let slice = &valid_rows[..k];
            let max_len = slice.iter().map(row_trimmable_len).max().unwrap_or(0);
            let chosen_for_k = if fits(batch.seq, slice) {
                Some((slice.to_vec(), false))
            } else {
                shrink_prefix_caps(max_len, page)
                    .into_iter()
                    .map(|cap| trim_rows_to_cap(slice, cap))
                    .find(|trimmed| fits(batch.seq, trimmed))
                    .map(|trimmed| (trimmed, true))
            };
            if let Some((rows, trimmed)) = chosen_for_k {
                let candidate = ReplayBatch {
                    seq: batch.seq,
                    rows,
                };
                if k >= 2 {
                    update_best(&mut best_multi, candidate, trimmed);
                } else {
                    update_best(&mut fallback_single, candidate, trimmed);
                }
                if !prefer_verbatim || !trimmed {
                    break;
                }
            }
        }
    }

    if prefer_verbatim
        && matches!(
            (&best_multi, &fallback_single),
            (Some((_, true)), Some((_, false)))
        )
    {
        return fallback_single.map(|(batch, _)| batch);
    }

    best_multi.or(fallback_single).map(|(batch, _)| batch)
}

type PrefillItem<'a> = (u32, usize, &'a [u32]);

/// Splits each `(slot, full_row, tokens)` slice at `tokens.len() / 2` into two ordered halves for
/// matched-sample `T/2 + T/2` chunked-prefill self-calibration (omitting empty leading halves for
/// 1-token sequences so every row still reaches its exact final length and scored tail).
fn split_items_at_half<'a>(
    items: &[PrefillItem<'a>],
) -> (Vec<PrefillItem<'a>>, Vec<PrefillItem<'a>>) {
    let mut first = Vec::with_capacity(items.len());
    let mut second = Vec::with_capacity(items.len());
    for &(slot, full_row, tokens) in items {
        let mid = tokens.len() / 2;
        if mid > 0 {
            first.push((slot, full_row, &tokens[..mid]));
        }
        if mid < tokens.len() {
            second.push((slot, full_row, &tokens[mid..]));
        }
    }
    (first, second)
}

struct ReplayPlanBuilder<'a> {
    shape: &'a ReplayShape,
    page: u32,
    buckets: Vec<Bucket>,
    steps: Vec<ReplayStep>,
    lengths: Vec<u32>,
}

impl ReplayPlanBuilder<'_> {
    /// Snaps `raw` to the smallest fitting serving bucket in `self.shape.serving_buckets` (same
    /// function, mode, extent, stride, and `microbatches == 1`, with prefill bounded by
    /// `chunk_size` so replay never outgrows its activation budget), falling back to `raw` when no
    /// serving bucket matches.
    fn align_bucket(&self, mut raw: Bucket) -> Bucket {
        let chunk_limit = self.shape.chunk_size();
        let best = self
            .shape
            .serving_buckets
            .iter()
            .filter(|sb| {
                sb.function == raw.function
                    && sb.mode == raw.mode
                    && sb.extent == raw.extent
                    && sb.microbatches == 1
                    && !sb.is_expert_join()
                    && !sb.is_media()
            })
            .filter(|sb| {
                if raw.is_decode() {
                    sb.rows >= raw.rows && sb.stride() == raw.stride()
                } else {
                    sb.rows >= raw.rows && sb.tokens >= raw.tokens && sb.tokens <= chunk_limit
                }
            })
            .filter(|sb| {
                if self.shape.expert_union {
                    sb.capacity == 0 || sb.capacity >= raw.tokens.max(1)
                } else {
                    sb.capacity == 0
                }
            })
            .min_by_key(|sb| (sb.tokens, sb.rows, sb.capacity));

        if let Some(matched) = best {
            let mut aligned = matched.clone();
            if self.shape.expert_union && aligned.capacity == 0 && !aligned.is_media() {
                aligned.capacity = aligned.tokens.max(1);
            }
            return aligned;
        }
        if self.shape.expert_union && raw.capacity == 0 && !raw.is_media() {
            raw.capacity = raw.tokens.max(1);
        }
        raw
    }

    fn bucket(&mut self, bucket: Bucket) -> usize {
        let bucket = self.align_bucket(bucket);
        match self.buckets.iter().position(|held| *held == bucket) {
            Some(index) => index,
            None => {
                self.buckets.push(bucket);
                self.buckets.len() - 1
            }
        }
    }

    /// Emits prefill chunk steps for `tokens` on `slot`. When `split_at_half` is true and
    /// `tokens.len() >= 2`, forces a split at `tokens.len() / 2` so `B == 1` self-calibration
    /// measures real GEMM/attention chunk perturbation without synthetic tokens.
    fn push_prefill_chunks(
        &mut self,
        slot: u32,
        full_row: usize,
        tokens: &[u32],
        chunk_size: usize,
        split_at_half: bool,
        score_last: bool,
    ) {
        let mut ranges: Vec<(usize, usize)> = Vec::new();
        if split_at_half && tokens.len() >= 2 {
            let mid = tokens.len() / 2;
            for (sub_start, sub_end) in [(0, mid), (mid, tokens.len())] {
                let mut pos = sub_start;
                while pos < sub_end {
                    let next = (pos + chunk_size).min(sub_end);
                    ranges.push((pos, next));
                    pos = next;
                }
            }
        } else {
            let mut pos = 0;
            while pos < tokens.len() {
                let next = (pos + chunk_size).min(tokens.len());
                ranges.push((pos, next));
                pos = next;
            }
        }

        let total_chunks = ranges.len();
        for (chunk_idx, (lo, hi)) in ranges.into_iter().enumerate() {
            let slice = &tokens[lo..hi];
            let count = slice.len() as u32;
            let start = self.lengths[(slot - 1) as usize];
            let scored = score_last && (chunk_idx + 1 == total_chunks);
            let bucket = self.bucket(Bucket::step(
                self.shape.prefill.clone(),
                StepMode::PREFILL_GREEDY,
                1,
                count,
            ));
            let columns = prefill_columns_from_tokens(
                slot,
                start,
                slice,
                (self.page, self.shape.max_model_len),
                self.shape.prefill.clone(),
            );
            let label = match start {
                0 => format!("prefill slot {slot} ({count})"),
                _ => format!("prefill slot {slot} ({start}..{})", start + count),
            };
            self.steps.push(ReplayStep {
                label,
                bucket,
                columns,
                scored,
                force_before: Vec::new(),
                logical_rows: vec![full_row],
            });
            self.lengths[(slot - 1) as usize] = start + count;
        }
    }

    /// Packs multi-row prefill token slices into batched prefill steps bounded by `chunk_size`
    /// tokens per step. When `score_last` is true, earlier prefix chunks run unscored so the final
    /// chunk of all rows can be scored together in one batched step when they fit within
    /// `chunk_size`.
    fn push_batched_prefill_tokens(
        &mut self,
        items: &[(u32, usize, &[u32])],
        chunk_size: usize,
        score_last: bool,
    ) {
        if items.is_empty() {
            return;
        }
        let chunk_size = chunk_size.max(1);
        let mut offsets = vec![0_usize; items.len()];

        let total_len: usize = items.iter().map(|(_, _, toks)| toks.len()).sum();
        let emit_step = |builder: &mut Self,
                         entries: Vec<(u32, u32, &[u32])>,
                         logical_rows: Vec<usize>,
                         scored: bool| {
            let total_tokens: usize = entries.iter().map(|(_, _, slice)| slice.len()).sum();
            let bucket = builder.bucket(Bucket::step(
                builder.shape.prefill.clone(),
                StepMode::PREFILL_GREEDY,
                entries.len() as u32,
                total_tokens as u32,
            ));
            let columns = batched_prefill_columns(
                &entries,
                (builder.page, builder.shape.max_model_len),
                builder.shape.prefill.clone(),
            );
            let desc = entries
                .iter()
                .map(|&(slot, start, slice)| format!("{slot}@{start}+{}", slice.len()))
                .collect::<Vec<_>>()
                .join(", ");
            let label = format!("batched prefill of {} ({desc})", entries.len());
            for &(slot, start, slice) in &entries {
                builder.lengths[(slot - 1) as usize] = start + slice.len() as u32;
            }
            builder.steps.push(ReplayStep {
                label,
                bucket,
                columns,
                scored,
                force_before: Vec::new(),
                logical_rows,
            });
        };

        if score_last && total_len > chunk_size {
            // Reserve a final tail of each row so all rows' last tokens land together in a single
            // batched scored step of at most `chunk_size` tokens.
            let per_row_tail = (chunk_size / items.len().max(1)).max(1);
            let tail_lens: Vec<usize> = items
                .iter()
                .map(|(_, _, toks)| toks.len().min(per_row_tail))
                .collect();
            let lead_ends: Vec<usize> = items
                .iter()
                .zip(&tail_lens)
                .map(|((_, _, toks), &tail)| toks.len() - tail)
                .collect();

            // Drain all leading chunks unscored in batched steps.
            loop {
                let mut entries = Vec::new();
                let mut logical_rows = Vec::new();
                let mut budget = chunk_size;
                for (idx, &(slot, full_row, tokens)) in items.iter().enumerate() {
                    let off = offsets[idx];
                    let end = lead_ends[idx];
                    if off >= end || budget == 0 {
                        continue;
                    }
                    let take = (end - off).min(budget);
                    let start = self.lengths[(slot - 1) as usize];
                    entries.push((slot, start, &tokens[off..off + take]));
                    logical_rows.push(full_row);
                    offsets[idx] = off + take;
                    budget -= take;
                }
                if entries.is_empty() {
                    break;
                }
                emit_step(self, entries, logical_rows, false);
            }

            // Emit the final batched scored step containing every row's tail.
            let mut entries = Vec::with_capacity(items.len());
            let mut logical_rows = Vec::with_capacity(items.len());
            for (idx, &(slot, full_row, tokens)) in items.iter().enumerate() {
                let off = offsets[idx];
                if off < tokens.len() {
                    let start = self.lengths[(slot - 1) as usize];
                    entries.push((slot, start, &tokens[off..]));
                    logical_rows.push(full_row);
                    offsets[idx] = tokens.len();
                }
            }
            if !entries.is_empty() {
                emit_step(self, entries, logical_rows, true);
            }
            return;
        }

        loop {
            let mut entries: Vec<(u32, u32, &[u32])> = Vec::new();
            let mut logical_rows: Vec<usize> = Vec::new();
            let mut budget = chunk_size;

            for (idx, &(slot, full_row, tokens)) in items.iter().enumerate() {
                let off = offsets[idx];
                if off >= tokens.len() || budget == 0 {
                    continue;
                }
                let remaining = tokens.len() - off;
                let take = remaining.min(budget);
                let start = self.lengths[(slot - 1) as usize];
                entries.push((slot, start, &tokens[off..off + take]));
                logical_rows.push(full_row);
                offsets[idx] = off + take;
                budget -= take;
            }
            if entries.is_empty() {
                break;
            }
            emit_step(self, entries, logical_rows, score_last);
        }
    }

    fn push_decode_step(
        &mut self,
        kind: &str,
        rows: &[(u32, u32)],
        stride: u32,
        force_before: Vec<(u32, Vec<u32>)>,
        logical_rows: Vec<usize>,
        scored: bool,
    ) {
        let count = rows.len() as u32;
        let bucket = self.bucket(Bucket::step(
            self.shape.decode.clone(),
            StepMode::DECODE_GREEDY,
            count,
            count * stride,
        ));
        let columns = decode_columns(
            rows,
            stride,
            (self.page, self.shape.max_model_len),
            self.shape.decode.clone(),
        );
        let positions = rows
            .iter()
            .map(|(slot, position)| format!("{slot}@{position}"))
            .collect::<Vec<_>>()
            .join(", ");
        self.steps.push(ReplayStep {
            label: format!("{kind} of {count} ({positions})"),
            bucket,
            columns,
            scored,
            force_before,
            logical_rows,
        });
        for &(slot, position) in rows {
            self.lengths[(slot - 1) as usize] = position + stride;
        }
    }
}

/// Builds prefill [`Columns`] directly from real token IDs `tokens` for `slot` starting at
/// position `start`.
pub(crate) fn prefill_columns_from_tokens(
    slot: u32,
    start: u32,
    tokens: &[u32],
    (page_size, max_kv_len): (u32, u32),
    function: Cow<'static, str>,
) -> Columns {
    batched_prefill_columns(&[(slot, start, tokens)], (page_size, max_kv_len), function)
}

/// Builds multi-row batched prefill [`Columns`] from `(slot, start_pos, tokens)` entries.
pub(crate) fn batched_prefill_columns(
    entries: &[(u32, u32, &[u32])],
    (page_size, max_kv_len): (u32, u32),
    function: Cow<'static, str>,
) -> Columns {
    let count = entries.len();
    let total_tokens: usize = entries.iter().map(|(_, _, toks)| toks.len()).sum();
    let mut calls = Vec::with_capacity(count);
    let mut positions = Vec::with_capacity(total_tokens);
    let mut seq_lens = Vec::with_capacity(count);
    let mut query_offsets = Vec::with_capacity(count + 1);
    let mut input_ids = Vec::with_capacity(total_tokens);
    let mut slots = Vec::with_capacity(count);

    let mut cursor = 0_i32;
    query_offsets.push(0);
    for (row, &(slot, start, tokens)) in entries.iter().enumerate() {
        let len = tokens.len() as u32;
        let end = start + len;
        calls.push(Row {
            slot,
            function: function.clone(),
            cache_group: 0,
            rows: row as u32..row as u32 + 1,
        });
        for pos in start..end {
            positions.push(pos as i32);
        }
        for &tok in tokens {
            input_ids.push(tok as i32);
        }
        seq_lens.push(end as i32);
        cursor += len as i32;
        query_offsets.push(cursor);
        slots.push(slot as i32);
    }

    Columns {
        rows: Rows {
            calls,
            positions: positions.clone(),
            cache_positions: positions,
            seq_lens,
            query_offsets,
            logits_rows: (0..count as i32).collect(),
        },
        input_ids,
        slots,
        parameters: vec![0.0; PARAMETER_COLUMNS as usize * count],
        draws: vec![DrawAddress::default(); count],
        page_size,
        max_kv_len,
        ..Columns::default()
    }
}

/// Builds batched decode/verification [`Columns`] for `rows` (`(slot, position)`), each advancing
/// `stride` tokens from each slot's device `Slots::future` row.
pub(crate) fn decode_columns(
    rows: &[(u32, u32)],
    stride: u32,
    (page_size, max_kv_len): (u32, u32),
    function: Cow<'static, str>,
) -> Columns {
    let count = rows.len();
    let calls = rows
        .iter()
        .enumerate()
        .map(|(row, &(slot, _))| Row {
            slot,
            function: function.clone(),
            cache_group: 0,
            rows: row as u32..row as u32 + 1,
        })
        .collect();
    let positions: Vec<i32> = rows
        .iter()
        .flat_map(|&(_, position)| (position..position + stride).map(|at| at as i32))
        .collect();
    let tokens = positions.len();
    Columns {
        rows: Rows {
            calls,
            positions: positions.clone(),
            cache_positions: positions,
            seq_lens: rows
                .iter()
                .map(|&(_, position)| (position + stride) as i32)
                .collect(),
            query_offsets: (0..=count as i32).map(|row| row * stride as i32).collect(),
            logits_rows: (0..count as i32).collect(),
        },
        input_ids: vec![-1; tokens],
        slots: rows.iter().map(|&(slot, _)| slot as i32).collect(),
        parameters: vec![0.0; PARAMETER_COLUMNS as usize * count],
        draws: vec![DrawAddress::default(); count],
        page_size,
        max_kv_len,
        ..Columns::default()
    }
}

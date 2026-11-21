//! The rows of a step's batches: a request's
//! call joins the batch of its group and phase as one token row ([`Scheduler::push_token_rows`])
//! or one media row ([`Scheduler::push_media_row`]), and a batch leaves the step with its
//! generation and the shape that selects its bucket ([`Scheduler::seal`]).
//!
//! A row carries a slot, positions and inputs, never a unit or a run: a token's cache position
//! in its request, a recurrent-state checkpoint's position in the request's state table, an
//! encoder output's position in its encoder-output table and a media product's position in its
//! product table. The workers find every block through their device block tables.
//!
//! # A token request's positions
//!
//! A token request's context is its prompt text (a resumed request's generated tokens included)
//! with the encoder blocks of each image at the image's prompt position, then its output. Its
//! cache positions count the context's rows, one per text token and one per row of an encoder
//! block, so `Request::num_computed_tokens` and `Request::num_prompt_tokens` count rows while
//! `Request::token_ids` holds the text and the output alone. A text token rotates from its
//! logical position; every row of an image's blocks rotates from the position after the text
//! before the image, and the text after the image continues `num_positions` later. A context
//! that ends with an image block samples nothing from its prompt, and its output starts with the
//! beginning-of-sequence token, which its first decode writes.
//!
//! The recurrent-state checkpoint that holds the state after cache position `b - 1`, `b` a
//! multiple of the state group's block size, lies at position `b / block - 1` of the request's
//! state table: the logical index of the block that ends at `b`, as for every cache group. The
//! state a prompt that transfers its KV keeps at its end `p`, which ends no block, lies at the
//! position of the block that holds token `p - 1` (`kv::state_position`).

use std::collections::BTreeMap;
use std::iter;
use std::ops::Range;
use std::sync::Arc;

use crate::batch::ValidationResult;
use crate::batch::philox::{DrawAddress, request_sampling_key};
use crate::batch::{
    Batch, Extent, MediaRow, NewSlot, Row, Shape, StateCopy, StepMode, VisionRows,
};
use proto::request::{GenerationRequest, RequestId, SamplingParams};
use uniserve::sampling::commit::{self, COMMIT_FIELDS};
use uniserve::sampling::parameters::{PARAMETER_COLUMNS, TEMPERATURE};

use super::kv::{kept_for, kept_from, restored};
use super::{Capacity, Request, Scheduler};

/// The sampler's parameter columns of one row.
const PARAMETERS: usize = PARAMETER_COLUMNS as usize;

impl Scheduler {
    /// Appends request `id`'s call of the token phase `phase` to `batch`, the batch of its group
    /// and phase: one row of `tokens` tokens, the count the step charged for the call (a prefill
    /// or refill chunk, one for a decode, one and the drafts for a verification), and the
    /// request's [`NewSlot`] when the group has not served it before.
    ///
    /// The call starts at the request's `num_computed_tokens`, a refill at its
    /// `num_draft_tokens`, which the caller advances after this returns. The caller has charged
    /// the call, found that the request holds the blocks it writes, and keeps every image block
    /// whole within one chunk.
    ///
    /// Returns false and appends nothing when the request's state does not state the row: a phase
    /// that is not a token phase, a request that is not a token request or holds no slot on the
    /// batch's group, a prefill past the prompt, a chunk that cuts an image block or reads an
    /// encoder output whose position is not known, a verification of more drafts than the request
    /// holds, a refill over image rows, a row other than a decode reading a token in flight, or a
    /// restore of the recurrent state at a position that ends no checkpoint block.
    #[must_use]
    pub(super) fn push_token_rows(
        &mut self,
        batch: &mut Batch,
        id: RequestId,
        function: &str,
        tokens: u32,
    ) -> bool {
        let Some(started) = self.append_token_row(batch, id, function, tokens) else {
            return false;
        };

        // The batch starts the request's sampling state on its slot; its later rows on the group
        // continue it.
        if started && let Some(request) = self.requests.get_mut(&id) {
            for attachment in &mut request.attachments {
                if attachment.0 == batch.group {
                    attachment.3 = true;
                }
            }
        }
        true
    }

    /// Appends the row of [`Scheduler::push_token_rows`]: every value is computed before the
    /// batch changes, so a row the request cannot state leaves the batch as it was. Returns
    /// whether the row started the request on the group.
    fn append_token_row(
        &self,
        batch: &mut Batch,
        id: RequestId,
        function: &str,
        tokens: u32,
    ) -> Option<bool> {
        let request = self.requests.get(&id)?;
        let input = generation(request)?;
        let capacity = &self.group(batch.group)?.capacity;
        let &(_, _, slot, seen) = request
            .attachments
            .iter()
            .find(|attached| attached.0 == batch.group)?;
        if slot == 0 || tokens == 0 {
            return None;
        }

        // Where the call starts and how many of its tokens the context gives: a verification's
        // first token is its committed token and the rest its drafts.
        let is_ingest = capacity.is_ingest(function);
        let is_verify = capacity.is_verify(function);
        let is_progress = capacity.is_progress(function);
        let is_decode = is_progress && !is_verify;
        let prompt = request.num_prompt_tokens;
        let (start, context_tokens, writes) = if is_ingest {
            (request.num_computed_tokens, tokens, true)
        } else if is_decode && tokens == 1 {
            (request.num_computed_tokens, 1, true)
        } else if is_verify {
            (request.num_computed_tokens, 1, true)
        } else {
            return None;
        };
        let end = start.checked_add(tokens)?;
        if is_ingest && end > prompt {
            return None;
        }

        // The row's input ids and rotary positions, its image blocks, the rotary position after
        // it, and the prompt text before its end.
        let bos = capacity.bos_token_id;
        let (mut ids, mut rotary, mut vision) = (Vec::new(), Vec::new(), Vec::new());
        let range = start..start.checked_add(context_tokens)?;
        let (mut after, text_end, cut) =
            context(request, range, bos, &mut ids, &mut rotary, &mut vision)?;
        // A verification's drafts are its slot's proposals on the device, which the step before
        // it proposed: the host stages those it read back, and none past them.
        let drafts = (tokens - context_tokens) as usize;
        for ahead in 0..drafts {
            let draft = match request.spec_token_ids.get(ahead) {
                Some(&draft) => i32::try_from(draft).ok()?,
                None => -1,
            };
            ids.push(draft);
            rotary.push(i32::try_from(after).ok()?);
            after = after.checked_add(1)?;
        }

        // One call writes an image block whole. A decode and a verification continue from their
        // slot's progress on the device, so only they read a token in flight.
        if cut || (!is_progress && ids.contains(&-1)) {
            return None;
        }

        // Only the chunk that ends the prompt samples, and not when the context ends with an
        // image block; a decode and a verification sample their row.
        let image_end = ends_with_image(input);
        let samples = if is_progress {
            true
        } else if is_ingest {
            end == prompt && !image_end
        } else {
            false
        };
        let generated = request.generated_ids();

        // A chunk of a prompt that does not end it states the input after it, the prompt's next
        // token, which a context that reads ahead of its positions embeds at the chunk's last
        // one; the row that samples, and one whose next position holds no token id (an image
        // block's), states none.
        let next = if is_ingest && !samples {
            let mut held = Vec::new();
            let range = end..end.checked_add(1)?;
            context(
                request,
                range,
                bos,
                &mut held,
                &mut Vec::new(),
                &mut Vec::new(),
            )
            .and_then(|_| held.first().copied())
            .filter(|id| *id >= 0)
            .unwrap_or(-1)
        } else {
            -1
        };

        // The tokens the row may not sample: under the `min_tokens` floor counted with the
        // tokens in flight, the end-of-sequence tokens; and the last token of each bad word.
        // A row joins behind steps in flight only where its bans are the same at every count
        // they may reach (`Request::bans_await_landing`).
        let banned = if samples {
            banned_tokens(
                &input.sampling,
                &capacity.eos_token_ids,
                generated,
                generated.len() + request.num_tokens_in_flight as usize,
                &[],
            )
        } else {
            Vec::new()
        };

        // A prefill of a request that scores its prompt names, for each token, the prompt token
        // after it: the next input, after the last the next prompt token, after the prompt's last
        // none. A chunk with image blocks scores nothing.
        let mut targets = vec![-1; tokens as usize];
        if is_ingest && input.sampling.prompt_logprobs_requested() && vision.is_empty() {
            let next = match input.prompt_token_ids.get(text_end) {
                Some(&token) => i32::try_from(token).ok()?,
                None => -1,
            };
            targets = ids.iter().skip(1).copied().chain([next]).collect();
        }

        // The recurrent state: the first row on a slot that continues from a cached prefix
        // restores the checkpoint the prefix ends at; a prompt chunk keeps the state at the last
        // block boundary it reaches, the chunk that ends a prompt that transfers its KV at the
        // prompt's end, a decode or a verification only at a multiple of the state interval.
        let (mut restore, mut keep, mut state_flag, mut state_interval_tokens) =
            (None, None, 0_u8, 0_u32);
        if let (Some(block), Some(interval)) = (
            state_block(capacity),
            super::group::state_interval(capacity),
        ) {
            state_interval_tokens = interval;
            if is_ingest {
                state_flag |= 1;
            }
            if is_ingest
                && start < end
                && end == request.num_prompt_tokens
                && request.generation().is_some_and(|input| input.transfer)
            {
                state_flag |= 2;
            }
            if !seen && start > 0 {
                restore = Some(restored(request, start, block)?);
            }
            keep = kept_for(
                request,
                is_ingest,
                (kept_from(request, is_verify, start), end),
                block,
                interval,
            );
        }

        // Each row draws at the rotary position of the token it samples, in its request's
        // stream. The stream draws once per applied decode and once for the prompt's token.
        let draw = DrawAddress {
            key: request_sampling_key(input.sampling.seed, 0, id.0, 0),
            position: u64::from(after),
        };
        let decoded = capacity
            .progress_function()
            .filter(|progress| !capacity.is_verify(progress))
            .and_then(|progress| request.completed.get(progress).copied())
            .unwrap_or(0);
        let drawn = decoded + u32::from(start >= prompt && !image_end);

        // The commit row: how the step advances the slot's device state.
        let mode = if is_decode {
            commit::mode::DECODE
        } else if is_verify {
            commit::mode::VERIFY
        } else if is_ingest && samples {
            commit::mode::EXPLICIT
        } else {
            commit::mode::CACHE
        };
        let columns = &batch.columns;
        let row = u32::try_from(columns.rows.calls.len()).ok()?;
        let first_token = u32::try_from(columns.input_ids.len()).ok()?;
        let tasks = columns.rows.logits_rows.iter().filter(|row| **row >= 0);
        let task = if samples {
            i64::try_from(tasks.count()).ok()?
        } else {
            -1
        };

        // A sampling prefill installs its token at the host's coordinates and a verification the
        // base its accepted span advances from; a decode advances from the slot's own state.
        let (logical, sampling, visible) = match mode {
            commit::mode::EXPLICIT => (i64::from(after), i64::from(drawn) + 1, 0),
            commit::mode::VERIFY => (i64::from(*rotary.first()?), i64::from(drawn), start.into()),
            _ => (0, 0, 0),
        };
        let mut cells = [0_i64; COMMIT_FIELDS];
        cells[commit::column::SLOT] = i64::from(slot);
        cells[commit::column::MODE] = mode;
        cells[commit::column::TASK] = task;
        // A prefill states its cache extent.
        cells[commit::column::CACHE_LENGTH] = if is_ingest { i64::from(end) } else { 0 };
        cells[commit::column::LOGICAL] = logical;
        cells[commit::column::SAMPLING] = sampling;
        cells[commit::column::VISIBLE] = visible;
        cells[commit::column::PENALTIES] = i64::from(samples && uses_penalties(&input.sampling));

        // The request's first row on the group starts its sampling state there: the tokens its
        // penalties count, its bias row, and the token ids before the row its model reads,
        // fewer where the request holds fewer before it.
        let new_slot = if seen {
            None
        } else {
            let range = start.saturating_sub(capacity.token_history)..start;
            let mut before = Vec::new();
            context(
                request,
                range,
                bos,
                &mut before,
                &mut Vec::new(),
                &mut Vec::new(),
            )?;
            let previous = before
                .iter()
                .map(|token| u32::try_from(*token).ok())
                .collect::<Option<Vec<u32>>>()?;

            // The bias row in the canonical order: a repeated token's last bias, and the allowed
            // tokens sorted once each.
            let bias: BTreeMap<u32, f32> = input.sampling.logit_bias.iter().copied().collect();
            let mut allowed = input.sampling.allowed_token_ids.clone();
            if let Some(allowed) = &mut allowed {
                allowed.sort_unstable();
                allowed.dedup();
            }
            let counted = uses_penalties(&input.sampling);
            Some(NewSlot {
                slot,
                history: if counted {
                    generated.to_vec()
                } else {
                    Vec::new()
                },
                bias: bias.into_iter().collect(),
                allowed,
                context: previous,
            })
        };

        let cache_positions = if writes {
            (start..end)
                .map(|position| i32::try_from(position).ok())
                .collect::<Option<Vec<_>>>()?
        } else {
            vec![-1; tokens as usize]
        };
        let seq_len = i32::try_from(end).ok()?;
        let query_end = i32::try_from(first_token.checked_add(tokens)?).ok()?;
        let logits_row = if samples {
            i32::try_from(row).ok()?
        } else {
            -1
        };
        let checkpoint = keep.map_or(Some(0), |boundary| i32::try_from(boundary).ok())?;
        let slot_column = i32::try_from(slot).ok()?;

        // Everything is stated: the row joins the batch.
        let columns = &mut batch.columns;
        let calls = columns.rows.calls.len();
        columns.rows.calls.push(Row {
            slot,
            function: batch.function.clone(),
            cache_group: 0,
            rows: row..row + 1,
        });
        columns.rows.positions.extend(rotary);
        columns.rows.cache_positions.extend(cache_positions);
        columns.rows.seq_lens.push(seq_len);
        if columns.rows.query_offsets.is_empty() {
            columns.rows.query_offsets.push(0);
        }
        columns.rows.query_offsets.push(query_end);
        columns.rows.logits_rows.push(logits_row);
        columns.input_ids.extend(ids);
        columns.slots.push(slot_column);
        columns.parameters.extend(parameters(&input.sampling));
        columns.draws.push(draw);
        push_commit(&mut columns.commit, calls, cells);
        columns.page_size = page_size(capacity);
        columns.max_kv_len = capacity.max_model_len;
        columns.state_interval = state_interval_tokens;

        // The optional columns: each stays empty until a row needs it.
        put(&mut columns.checkpoints, calls, vec![checkpoint], 0);
        put(&mut columns.next_ids, calls, vec![next], -1);
        put(&mut columns.state_flags, calls, vec![state_flag], 0);
        // A restore copies the checkpoint into the request's live block before the forward; a
        // kept boundary is written by the forward itself into its block, which the row's
        // `checkpoints` entry names.
        if let Some(position) = restore {
            columns.state_copies.push(StateCopy { slot, position });
        }
        columns
            .vision
            .extend(vision.into_iter().map(|rows| VisionRows {
                token: first_token + rows.token,
                ..rows
            }));
        let adjusts =
            !input.sampling.logit_bias.is_empty() || input.sampling.allowed_token_ids.is_some();
        put(&mut columns.biased, calls, vec![adjusts], false);
        put(&mut columns.banned, calls, vec![banned], Vec::new());
        put(&mut columns.targets, first_token as usize, targets, -1);

        batch.requests.push(id);
        batch.new_slots.extend(new_slot);
        Some(!seen)
    }

    /// Appends request `id`'s image encoding call of `function` to `batch`: one media row writing
    /// the encoder output of its next encoder block to compute (`Request::num_encoded_inputs`),
    /// named by its position in the request's encoder-output table.
    ///
    /// Returns false and appends nothing when the request's state does not state the row: a
    /// function the request has no call of, or no slot on the batch's group.
    #[must_use]
    pub(super) fn push_media_row(&self, batch: &mut Batch, id: RequestId, function: &str) -> bool {
        let Some(request) = self.requests.get(&id) else {
            return false;
        };
        let Some(capacity) = self.group(batch.group).map(|group| &group.capacity) else {
            return false;
        };
        let Some(slot) = request.slot_on(batch.group).filter(|slot| *slot != 0) else {
            return false;
        };

        let proto::request::Request::Generation(input) = &request.input;
        let Some(row) = image_row(request, input, capacity, function, slot) else {
            return false;
        };

        batch.requests.push(id);
        batch.media.push(row);
        true
    }

    /// Completes a batch the step formed: stamps the generation it is assembled for and the step
    /// values its ranks read (the copy budget, and a token batch's synthetic acceptance rates),
    /// orders its new slots, states the shape that selects its bucket, and checks it
    /// ([`Batch::check`]).
    /// The batch's number is the one it was formed with.
    ///
    /// The shape's rows and tokens are the batch's own. A prefill or refill batch is served by
    /// the scoring variant when a row scores its prompt, by the writing one when no row samples,
    /// greedily when every row that samples is greedy and with a draw otherwise; a decode or a
    /// verification batch greedily only when every row is greedy. A media batch is served by its
    /// phase's variant, and a video request's batch states its first request's extent, by which
    /// the workers find the bucket that holds it.
    ///
    /// # Errors
    ///
    /// The first rule of the batch [`Batch::check`] finds broken, which is a defect of the rows
    /// the step appended.
    pub(super) fn seal(&self, batch: &mut Batch) -> ValidationResult<()> {
        batch.kernels = self.generations.kernels();
        batch.schedule = self.generations.schedule();
        batch.revision = self.budget.revision;
        batch.copy_budget = self.budget.copy_budget;
        batch.new_slots.sort_unstable_by_key(|new| new.slot);
        if let Some(shape) = self.shape(batch) {
            batch.shape = shape;
        }
        if !batch.shape.is_media() {
            // A token batch carries the acceptance rule of its revision to every rank, which its
            // verifications read; a media batch states no token columns.
            batch
                .columns
                .synthetic_conditional_rates
                .clone_from(&self.budget.synthetic_conditional_rates);
        }
        batch.check()
    }

    /// The shape of [`Scheduler::seal`]; `None` for a batch that names no phase.
    fn shape(&self, batch: &Batch) -> Option<Shape> {
        let columns = &batch.columns;

        // A row qualifies for the pure-greedy bucket only when its temperature is zero and it
        // needs no per-request logit shaping (penalties, logit bias, bans) or generated token
        // logprobs. Any row needing shaping or logprobs routes to the sampled variant, which
        // serves temperature 0.0 as a deterministic draw with full shaping and scoring.
        let one_row_per_call = columns.rows.calls.len() == columns.rows();
        let greedy = |row: usize| {
            let base = row * PARAMETERS;
            let temp = columns
                .parameters
                .get(base + TEMPERATURE as usize)
                .copied()
                .unwrap_or(0.0);
            if temp != 0.0 {
                return false;
            }
            // Offsets 4, 5, 6: repetition, frequency, presence penalties (`uniserve::sampling::parameters`).
            let rep = columns.parameters.get(base + 4).copied().unwrap_or(1.0);
            let freq = columns.parameters.get(base + 5).copied().unwrap_or(0.0);
            let pres = columns.parameters.get(base + 6).copied().unwrap_or(0.0);
            if rep != 1.0 || freq != 0.0 || pres != 0.0 {
                return false;
            }
            if columns.biased.get(row).copied().unwrap_or(false) {
                return false;
            }
            if columns.banned.get(row).is_some_and(|b| !b.is_empty()) {
                return false;
            }
            let owner = if one_row_per_call {
                Some(row)
            } else {
                columns
                    .rows
                    .calls
                    .iter()
                    .position(|call| call.rows.contains(&(row as u32)))
            };
            if owner
                .and_then(|idx| batch.requests.get(idx))
                .and_then(|id| self.requests.get(id))
                .and_then(Request::generation)
                .is_some_and(|input| input.sampling.generated_logprobs_requested())
            {
                return false;
            }
            true
        };
        let sampling: Vec<usize> = (0..columns.rows())
            .filter(|row| {
                columns
                    .rows
                    .logits_rows
                    .get(*row)
                    .is_some_and(|logits| *logits >= 0)
            })
            .collect();
        let scores = columns.targets.iter().any(|target| *target >= 0);
        let greedy_endings = sampling.iter().all(|row| greedy(*row));
        let greedy_rows = (0..columns.rows()).all(greedy);

        let capacity = &self.group(batch.group)?.capacity;
        let f = batch.function.as_ref();
        let mode = if capacity.is_ingest(f) {
            if scores {
                StepMode::PREFILL_SCORED
            } else if sampling.is_empty() {
                StepMode::PREFILL_WRITE
            } else if greedy_endings {
                StepMode::PREFILL_GREEDY
            } else {
                StepMode::PREFILL_OUTPUT
            }
        } else if capacity.is_verify(f) {
            if greedy_rows {
                StepMode::VERIFY_GREEDY
            } else {
                StepMode::VERIFY_SAMPLED
            }
        } else if capacity.is_progress(f) {
            if greedy_rows {
                StepMode::DECODE_GREEDY
            } else {
                StepMode::DECODE_SAMPLED
            }
        } else if capacity.is_encoder(f) {
            StepMode::HOST
        } else {
            return None;
        };

        let function = if mode.host {
            capacity
                .buckets
                .iter()
                .find(|shape| shape.function == f && shape.mode.host)
                .or_else(|| capacity.buckets.iter().find(|shape| shape.mode.host))
                .map_or_else(|| batch.function.clone(), |shape| shape.function.clone())
        } else {
            batch.function.clone()
        };
        let rows = if mode.host {
            batch.media.len()
        } else {
            columns.rows()
        };
        Some(Shape {
            function,
            mode,
            rows: u32::try_from(rows).ok()?,
            tokens: u32::try_from(columns.tokens()).ok()?,
            extent: Extent::None,
        })
    }
}

/// The tokens a request sampling with `sampling` may not sample after its `generated` tokens,
/// `count` of them generated in all (those in flight included), followed by `drafts`: its
/// end-of-sequence tokens `eos` while it is under its `min_tokens` floor, and the last token of
/// every bad word whose prefix the generated tokens and the drafts end with (vLLM's
/// `apply_bad_words`, over the output alone). Sorted and deduplicated.
pub(super) fn banned_tokens(
    sampling: &SamplingParams,
    eos: &[u32],
    generated: &[u32],
    count: usize,
    drafts: &[u32],
) -> Vec<u32> {
    let mut banned = Vec::new();
    if count.saturating_add(drafts.len()) < sampling.min_tokens {
        banned.extend_from_slice(eos);
    }

    for word in &sampling.bad_words_ids {
        let Some((&last, prefix)) = word.split_last() else {
            continue;
        };
        // The history is the generated tokens, then the drafts: a prefix longer than the drafts
        // ends in the generated tokens, a shorter one in the drafts alone.
        let ends = if prefix.len() <= drafts.len() {
            drafts.ends_with(prefix)
        } else {
            let (head, tail) = prefix.split_at(prefix.len() - drafts.len());
            tail == drafts && generated.ends_with(head)
        };
        if ends {
            banned.push(last);
        }
    }

    banned.sort_unstable();
    banned.dedup();
    banned
}

/// Appends the input id and rotary position of each of a token request's cache positions in
/// `range`, and each image block the range holds whole, with its first token counted from the
/// range's start. Returns the rotary position at `range.end`, the prompt text tokens before it,
/// and whether the range cuts an image block.
///
/// A text or output token embeds its id. An image block's rows embed 0 and rotate from the
/// image's start. An output token still in flight is -1, and a context that ends with an image
/// block puts `bos` first in its output.
///
/// The request's `token_ids` hold one entry per cache position of its context (`Request::new`):
/// the text between its image blocks, a 0 for each block row, a resumed request's generated
/// tokens; its output follows from `num_prompt_tokens`. A segment of text is read at its cache
/// positions, and the text index of the range's end counts the text alone.
///
/// `None` for a request that is not a token request, or a block held whole whose encoder output
/// has no known position.
fn context(
    request: &Request,
    range: Range<u32>,
    bos: u32,
    ids: &mut Vec<i32>,
    rotary: &mut Vec<i32>,
    vision: &mut Vec<VisionRows>,
) -> Option<(u32, usize, bool)> {
    let input = generation(request)?;
    let prompt = input.prompt_token_ids.len() + input.generated_token_ids.len();
    let output = request
        .token_ids
        .get(usize::try_from(request.num_prompt_tokens).ok()?..)?;

    // Where the next segment starts: its cache and rotary positions, the text and the encoder
    // blocks before it. The rotary position and the text at the range's end, once reached.
    let (mut cache, mut logical, mut written, mut block) = (0_u32, 0_u32, 0_usize, 0_usize);
    let mut end = None;
    let mut cut = false;

    let images = &input.multimodal_inputs.images;
    for image in images.iter().map(Some).chain(iter::once(None)) {
        // The text before the image, or after the last one, at its cache positions.
        let until = image.map_or(prompt, |image| image.position as usize);
        let from = usize::try_from(cache).ok()?;
        let segment = request
            .token_ids
            .get(from..from.checked_add(until.checked_sub(written)?)?)?;
        let count = u32::try_from(segment.len()).ok()?;
        let segment_end = cache.checked_add(count)?;
        if end.is_none() && range.end < segment_end {
            end = Some((
                logical + (range.end - cache),
                written + (range.end - cache) as usize,
            ));
        }
        for position in range.start.max(cache)..range.end.min(segment_end) {
            let offset = position - cache;
            ids.push(i32::try_from(*segment.get(offset as usize)?).ok()?);
            rotary.push(i32::try_from(logical + offset).ok()?);
        }
        cache = segment_end;
        logical = logical.checked_add(count)?;
        written = until;

        let Some(image) = image else {
            break;
        };
        for encoder in &image.encoders {
            let rows = encoder.num_cache_tokens.or(encoder.max_cache_tokens)?;
            let block_end = cache.checked_add(rows)?;
            if end.is_none() && range.end < block_end {
                end = Some((logical, written));
            }
            if range.start < block_end && cache < range.end {
                let (from, to) = (range.start.max(cache), range.end.min(block_end));
                if (from, to) == (cache, block_end) {
                    let feature = request.encodings.get(block)?.1?;
                    vision.push(VisionRows {
                        token: cache - range.start,
                        rows,
                        start: logical,
                        feature,
                    });
                } else {
                    cut = true;
                }
                let start = i32::try_from(logical).ok()?;
                ids.extend(iter::repeat_n(0, (to - from) as usize));
                rotary.extend(iter::repeat_n(start, (to - from) as usize));
            }
            cache = block_end;
            block += 1;
        }
        logical = logical.checked_add(image.num_positions)?;
    }

    // The output, after the beginning-of-sequence token when the context ends with an image.
    let lead = usize::from(ends_with_image(input));
    for position in range.start.max(cache)..range.end {
        let index = (position - cache) as usize;
        let id = match index.checked_sub(lead) {
            None => i32::try_from(bos).ok()?,
            Some(index) => match output.get(index) {
                Some(&token) => i32::try_from(token).ok()?,
                None => -1,
            },
        };
        ids.push(id);
        rotary.push(i32::try_from(logical.checked_add(position - cache)?).ok()?);
    }

    let (after, text_end) = end.unwrap_or((logical + range.end.saturating_sub(cache), prompt));
    Some((after, text_end, cut))
}

/// The row of a token request's image encoding on slot `slot`: the image of its next encoder
/// block to compute, written to that block's encoder output. Encoder input `i`'s output lies at
/// position `i` of the request's encoder-output table, where its admission allocated it when no
/// `Pin` found it (`kv/tables.rs`); `Request::encodings` states the position once the output is
/// held, which is what a prefill reading it waits for, not the encode that computes it.
fn image_row(
    request: &Request,
    input: &GenerationRequest,
    capacity: &Capacity,
    function: &str,
    slot: u32,
) -> Option<MediaRow> {
    let block = request.num_encoded_inputs as usize;
    let (image, encoder) = input
        .multimodal_inputs
        .images
        .iter()
        .flat_map(|image| image.encoders.iter().map(move |encoder| (image, encoder)))
        .nth(block)?;
    if capacity.encoder_kind(function) != Some(encoder.encoder) {
        return None;
    }
    let output = u32::try_from(block).ok()?;

    Some(MediaRow {
        request: request.id,
        slot,
        conditioning: Vec::new(),
        media: Vec::new(),
        step: 0,
        steps: 0,
        seed: 0,
        width: 0,
        height: 0,
        frames: encoder.num_cache_tokens.unwrap_or(0),
        rounds: 0,
        unit: 0,
        rank: None,
        image: Some(Arc::from(image.encoded.as_slice())),
        results: vec![output],
        reads: 0,
    })
}

/// The token request a request is.
fn generation(request: &Request) -> Option<&GenerationRequest> {
    let proto::request::Request::Generation(input) = &request.input;
    Some(input)
}

/// Whether a token request's context ends with an image block: its last image lies at the end
/// of a prompt to which no generated tokens were appended.
fn ends_with_image(input: &GenerationRequest) -> bool {
    input.generated_token_ids.is_empty()
        && input
            .multimodal_inputs
            .images
            .last()
            .is_some_and(|image| image.position as usize == input.prompt_token_ids.len())
}

/// The sampler's parameter columns of one row, in the sampler's order: temperature, top-k,
/// top-p, min-p, the repetition, frequency and presence penalties, and the log-probabilities it
/// reports (`uniserve::sampling::parameters::LOGPROBS`).
fn parameters(sampling: &SamplingParams) -> [f32; PARAMETERS] {
    let logprobs = match sampling.generated_logprobs_requested() {
        true => sampling.n_logprobs as f32 + 1.0,
        false => 0.0,
    };
    [
        sampling.temperature,
        sampling.top_k as f32,
        sampling.top_p,
        sampling.min_p,
        sampling.repetition_penalty,
        sampling.frequency_penalty,
        sampling.presence_penalty,
        logprobs,
    ]
}

/// Whether a request's token-count penalties shape its selection: vLLM's
/// `SamplingParams::uses_penalties`, which the commit table states per sampling row.
fn uses_penalties(sampling: &SamplingParams) -> bool {
    sampling.repetition_penalty != 1.0
        || sampling.frequency_penalty != 0.0
        || sampling.presence_penalty != 0.0
}

/// The KV page size in tokens a token batch states: the block size of the model's first cache
/// group of key and value rows, or of its first cache group; 0 for a group that holds no cache.
fn page_size(capacity: &Capacity) -> u32 {
    let groups = &capacity.cache_groups;
    groups
        .iter()
        .find(|(kind, _)| kind.required_rows())
        .or(groups.first())
        .map_or(0, |&(_, block)| block)
}

/// The block size in tokens of the model's recurrent-state cache group, when it keeps one.
fn state_block(capacity: &Capacity) -> Option<u32> {
    capacity
        .cache_groups
        .iter()
        .find(|(kind, _)| kind.is_overwrite())
        .map(|&(_, block)| block)
        .filter(|block| *block > 0)
}

/// Appends one call's cells to a commit table laid out column-major over `calls` calls: cell
/// `c` ends column `c`, which then holds `calls + 1` cells.
fn push_commit(table: &mut Vec<i64>, calls: usize, cells: [i64; COMMIT_FIELDS]) {
    for (column, cell) in cells.into_iter().enumerate() {
        table.insert(column * (calls + 1) + calls, cell);
    }
}

/// Appends `values` to an optional column of `before` entries when it is full: the column stays
/// empty while every value is `absent`, and is filled with `absent` up to `before` once one is
/// not.
fn put<T: Clone + PartialEq>(column: &mut Vec<T>, before: usize, values: Vec<T>, absent: T) {
    if column.is_empty() && values.iter().all(|value| *value == absent) {
        return;
    }
    column.resize(before, absent);
    column.extend(values);
}

#[cfg(test)]
mod tests;

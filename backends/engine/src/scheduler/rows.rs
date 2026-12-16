//! The rows of a launched step: each `LaunchRow` of a group's `Launch` becomes one row of a token
//! batch of its function ([`Scheduler::token_batch`]), and the batch leaves with the generation
//! and the shape that selects its bucket ([`Scheduler::seal`]).
//!
//! A row states what the machine launched and nothing it decided here: its slot (the device slot
//! of the request's owner, which its `Attached` stated), its positions `[base, base + bound)`,
//! and either the prompt tokens the host stages (`LaunchRow::staged`) or nothing to stage, the
//! row continuing from the slot's progress on the device (a decode, a verification), whose host
//! values only state where the scheduler expects it to start. The workers find every page through
//! their device tables, which the pool's placements entered before the launch.
//!
//! A continued row's expected positions are stated again when its batch leaves the group's queue
//! for the executor ([`Scheduler::restate`]): a batch can wait there behind others while an
//! earlier step of its request lands with drafts rejected, and that landing takes the later steps
//! back and releases the blocks past what they then reserve, which the workers' tables give up
//! before the batch reaches them. The positions stated at the launch would name those blocks;
//! those stated at the submission lie within what the request still holds.
//!
//! What a row reads of the request is immutable (its sampling parameters, its prompt) or the
//! machine's record (the tokens `Requests` committed, for the bans and the penalties' history).
//!
//! A row of a request with images rotates each position from its logical place
//! (`images::rotary`), and a prompt chunk names the image blocks the machine says it encodes
//! (`LaunchRow::encodes`) as the batch's vision rows, each with its image: the runner encodes
//! them before the forward, which reads their rows in place of the block's tokens.

use std::borrow::Cow;
use std::collections::BTreeMap;

use hlse::sampling::parameters::{
    FREQUENCY_PENALTY, LOGPROBS, MIN_P, PARAMETER_COLUMNS, PRESENCE_PENALTY, REPETITION_PENALTY,
    TEMPERATURE, TOP_K, TOP_P,
};
use hlse_core::serving::LaunchRow;
use proto::request::SamplingParams;
use storage::runtime::GroupId;

use crate::batch::philox::{DrawAddress, request_sampling_key};
use crate::batch::{
    BatchExtent, BatchId, Capacity, NewSlot, Row, ScheduleOutput, Shape, StateCopy, StepMode,
    ValidationError,
};

use super::images::ImageBlock;
use super::{Scheduler, images};

/// The sampler's parameter columns of one row.
const PARAMETERS: usize = PARAMETER_COLUMNS as usize;

/// Reason a freshly assembled token batch failed sealing ([`Scheduler::seal`]).
#[derive(Debug)]
enum SealError {
    /// Batch targets a worker group not registered on this scheduler.
    UnknownGroup,
    /// Batch function is neither an ingest nor a progress function of its group.
    UnservedFunction,
    /// Row or token count exceeded the wire `u32` range.
    DimensionOverflow,
    /// Batch failed structural validation ([`ScheduleOutput::check`]).
    Validation(ValidationError),
}

impl std::fmt::Display for SealError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UnknownGroup => write!(f, "unknown worker group"),
            Self::UnservedFunction => write!(f, "function not served by worker group"),
            Self::DimensionOverflow => write!(f, "batch row or token count exceeds u32"),
            Self::Validation(err) => write!(f, "batch validation failed: {err:?}"),
        }
    }
}

/// Borrows standard model function names statically so assembling and sealing token/media batches
/// avoids per-step `String` allocations across `ScheduleOutput`, `Shape`, and every `Row`.
pub(super) fn intern_function_name(name: &str) -> Cow<'static, str> {
    match name {
        "forward" => Cow::Borrowed("forward"),
        "prefill" => Cow::Borrowed("prefill"),
        "decode" => Cow::Borrowed("decode"),
        "verify" => Cow::Borrowed("verify"),
        "encode" => Cow::Borrowed("encode"),
        _ => Cow::Owned(name.to_owned()),
    }
}

impl Scheduler {
    /// The token batch of `rows`, the rows of one function of a group's launched step, numbered
    /// `id`: one row per request, in the order of `rows`. `None` names the first row whose
    /// request cannot be stated (no entry, no slot, or a position past what a column holds),
    /// which the caller fails.
    pub(super) fn token_batch(
        &mut self,
        id: BatchId,
        group: GroupId,
        function: &str,
        rows: &[LaunchRow],
    ) -> Result<ScheduleOutput, usize> {
        let function = intern_function_name(function);
        let mut batch = ScheduleOutput {
            id,
            group,
            function: function.clone(),
            kernels: 0,
            schedule: 0,
            revision: 0,
            copy_budget: 0,
            shape: Shape {
                function,
                mode: StepMode::default(),
                rows: 0,
                tokens: 0,
                extent: BatchExtent::None,
            },
            requests: Vec::new(),
            columns: crate::batch::Columns::default(),
            media: Vec::new(),
            new_slots: Vec::new(),
        };
        for (index, row) in rows.iter().enumerate() {
            if self.append_row(&mut batch, row).is_none() {
                return Err(index);
            }
        }
        if let Err(err) = self.seal(&mut batch) {
            tracing::warn!(
                group = batch.group.0,
                function = %batch.function,
                reason = %err,
                "failed to seal token batch"
            );
            return Err(0);
        }
        // The batch starts each request's sampling state on its slot and restores its state:
        // its later rows on the group continue them.
        for row in rows {
            if let Some(entry) = self.requests.get_mut(&row.request) {
                entry.cursor.mark_launched(row.staged.map(|(_, to)| to));
                entry.binding.restore = None;
            }
        }
        Ok(batch)
    }

    /// Where a row of request `row.request`'s step continued from the device is expected to
    /// start: past the positions the machine counts committed and the bounds of the request's
    /// launched steps before it that the machine still counts in flight, those launched at a step
    /// below `step` (every launched step when `step` is `None`: the row's own launch is not kept
    /// yet). A request's steps launch in the order the machine picked them, so these are the
    /// steps the device runs before the row, and the device writes the row from the slot's
    /// progress they leave.
    ///
    /// A landing that commits fewer positions than a step's bound takes every later step back
    /// by the difference, so the base the machine picked the row's step at may have passed where
    /// the device writes it. The expected positions are those the machine's reservation keeps for
    /// the step now: below the reach of every later step's reservation, some of which may not
    /// be placed yet, and within what the step's own placement covered (`base + bound`).
    ///
    /// Reads `Serving::committed()` so both running requests and requests that just ended
    /// (`entry.ended.is_some()`, e.g., `End::Stopped` on `max_tokens`/EOS or cancellation) while
    /// this launched row was still waiting in `groups[index].queued` restate from the exact
    /// position `Contexts` committed, published read-only, and kept/released blocks around.
    /// Reading `Requests::rec_pos` instead would pull the row back into a published read-only
    /// block whenever a multi-token speculative step hit a stop fact before its last token;
    /// falling back to stale `row.base` would write into a trailing block `Contexts::commit`
    /// released after draft rejection.
    fn continued_start(&self, row: &LaunchRow, step: Option<u64>) -> usize {
        let Some(computed) = self.serving.committed(row.request) else {
            return row.base;
        };
        let before = self.exec.pending_bound_for(row.request, step);
        computed.saturating_add(before).min(row.base)
    }

    /// States again, from the machine's view now, the expected positions of each row of `batch`
    /// that continues from the device ([`Scheduler::continued_start`]): its tokens' cache and
    /// rotary positions, its sequence length and the position its draw is addressed at. `rows`
    /// are the launched rows of the batch's calls, in their order, launched at the machine's
    /// step `step`. A staged row, whose positions are its prompt's, is left as it is, and so is a
    /// batch whose calls `rows` does not describe (a carrier of no rows, a media batch).
    ///
    /// The scheduler calls it as the batch leaves the group's queue for the executor (module
    /// documentation): every release the machine stated before is stamped into the workers'
    /// tables ahead of the batch, and every later one behind it.
    pub(super) fn restate(&self, batch: &mut ScheduleOutput, step: u64, rows: &[LaunchRow]) {
        let columns = &mut batch.columns;
        if columns.rows.calls.len() != rows.len() || columns.draws.len() != rows.len() {
            return;
        }
        for (call, row) in columns.rows.calls.iter().zip(rows) {
            if row.staged.is_some() {
                continue;
            }
            let Some(entry) = self.requests.get(&row.request) else {
                continue;
            };
            let index = call.rows.start as usize;
            let span = columns
                .rows
                .query_offsets
                .get(index)
                .zip(columns.rows.query_offsets.get(index + 1))
                .and_then(|(first, last)| {
                    Some(usize::try_from(*first).ok()?..usize::try_from(*last).ok()?)
                })
                .filter(|span| {
                    span.len() == row.bound && span.end <= columns.rows.cache_positions.len()
                });
            let Some(span) = span else {
                continue;
            };

            let start = self.continued_start(row, Some(step));
            let end = start + row.bound;
            let (Ok(seq_len), Ok(draw)) = (i32::try_from(end), u64::try_from(end)) else {
                continue;
            };
            if !(start..end).all(|position| {
                i32::try_from(position).is_ok() && rotary(&entry.images, position).is_some()
            }) {
                continue;
            }
            for (token, position) in span.zip(start..end) {
                columns.rows.cache_positions[token] = position as i32;
                if let Some(pos) = rotary(&entry.images, position) {
                    columns.rows.positions[token] = pos;
                }
            }
            columns.rows.seq_lens[index] = seq_len;
            columns.draws[index].position = draw;
        }
    }

    /// Appends `row` to `batch`; `None`, with the batch unchanged, when the row cannot be stated.
    fn append_row(&mut self, batch: &mut ScheduleOutput, row: &LaunchRow) -> Option<()> {
        let id = row.request;
        let ban_mask = if row.samples {
            let vocab = self.vocab_index();
            if let (Some(entry), Some(vocab)) = (self.requests.get_mut(&id), vocab.as_deref()) {
                entry
                    .grammar
                    .as_mut()
                    .map_or_else(Vec::new, |matcher| matcher.ban_mask(vocab))
            } else {
                Vec::new()
            }
        } else {
            Vec::new()
        };
        let capacity = &self.group(batch.group)?.capacity;
        let entry = self.requests.get(&id)?;
        let (owner, _) = entry.owner?;
        let slot = self.pair.slot_of(owner)?;
        let record = self.serving.requests().get(row.request)?;
        let input = &entry.input;

        // The record's tokens: its prompt, then what it generated here. A resumed request's
        // rows stage its whole record from the host, the generated tokens among them. Read in
        // place: a row reads a chunk, one token or the history before it, never the whole record,
        // which a long context makes as large as its prompt (a 125k-token prompt is 500 KB a row).
        let (prompt, generated_here) = (&record.prompt, &record.generated);
        let written = |position: usize| -> Option<u32> {
            match position.checked_sub(prompt.len()) {
                None => prompt.get(position).copied(),
                Some(after) => generated_here.get(after).copied(),
            }
        };
        let written_range = |from: usize, to: usize| -> Option<Vec<u32>> {
            (from <= to).then_some(())?;
            (from..to).map(written).collect()
        };

        let start = match row.staged {
            Some(_) => row.base,
            None => self.continued_start(row, None),
        };
        let end = start.checked_add(row.bound)?;
        let rotary_of = |position: usize| rotary(&entry.images, position);
        let (ids_len, first_position, end_position) = match row.staged {
            Some((from, to)) => {
                (from <= to).then_some(())?;
                for position in from..to {
                    let token = written(position)?;
                    i32::try_from(token).ok()?;
                    rotary_of(position)?;
                    i32::try_from(position).ok()?;
                }
                (to - from, from, to)
            }
            None => {
                for position in start..end {
                    rotary_of(position)?;
                    i32::try_from(position).ok()?;
                }
                (row.bound, start, end)
            }
        };
        let tokens = u32::try_from(ids_len).ok()?;

        // A prompt chunk of a request that scores its prompt names, at each position, the prompt
        // token after it, which the model scores there; the prompt's last position names none.
        // Positions scored before (a chunk computed again after a preemption) are not scored
        // twice.
        // A request with images scores the text of its record: a position whose next is an
        // image's row or the first token after a block scores nothing.
        let text_end = if entry.images.is_empty() {
            input.prompt_token_ids.len()
        } else {
            entry.prompt.len() - input.generated_token_ids.len()
        };
        let in_block = |position: usize| {
            entry
                .images
                .iter()
                .any(|block| block.offset <= position && position < block.end())
        };
        let targets: Vec<i32> = match row.staged {
            Some((from, to)) if input.sampling.prompt_logprobs_requested() => (from..to)
                .map(|position| {
                    let next = if entry.images.is_empty() {
                        input.prompt_token_ids.get(position + 1).copied()
                    } else if position + 1 < text_end
                        && !in_block(position)
                        && !in_block(position + 1)
                    {
                        written(position + 1)
                    } else {
                        None
                    };
                    match next {
                        Some(token) if position >= entry.cursor.scored => {
                            i32::try_from(token).unwrap_or(-1)
                        }
                        _ => -1,
                    }
                })
                .collect(),
            _ => Vec::new(),
        };

        // A chunk that does not end the prompt states the prompt's token after it, which a
        // context whose positions depend on the input after them embeds at its last position.
        let following = match row.staged {
            Some((_, to)) if !row.samples => written(to)
                .and_then(|token| i32::try_from(token).ok())
                .unwrap_or(-1),
            _ => -1,
        };

        // The request's output so far: what it generated before it came to this engine (the tail
        // of the machine's prompt), then what the machine committed here. Avoid cloning the full
        // history on every decode step unless a new slot actually needs it for token penalties.
        let prior_generated = &input.generated_token_ids;
        let recent_generated = &record.generated;
        let generated_len = prior_generated.len().saturating_add(recent_generated.len());

        // The tokens the row may not sample: the end-of-sequence tokens under the `min_tokens`
        // floor, counted with the positions past the record its steps in flight may commit, and
        // the last token of each bad word the generated tokens end with.
        let ahead = start.saturating_sub(record.prompt.len().max(record.computed()));
        let banned = if row.samples {
            banned_tokens(
                &input.sampling,
                &capacity.eos_token_ids,
                prior_generated,
                recent_generated,
                generated_len.saturating_add(ahead),
            )
        } else {
            Vec::new()
        };

        // Each row draws at the position of the token it samples, in its request's stream.
        let draw = DrawAddress {
            key: request_sampling_key(input.sampling.seed, 0, row.request.0, 0),
            position: u64::try_from(end).ok()?,
        };
        let penalties = row.samples && uses_penalties(&input.sampling);
        let biased =
            !input.sampling.logit_bias.is_empty() || input.sampling.allowed_token_ids.is_some();

        // The request's first row on the group starts its sampling state there: the tokens its
        // penalties count, its bias row, and the token ids before the row its model reads.
        let new_slot = if entry.cursor.seen {
            None
        } else {
            let history = capacity.token_history as usize;
            // The `history` tokens before the row's start, of those the record holds.
            let held = start.min(prompt.len() + generated_here.len());
            let context = written_range(held.saturating_sub(history), held)?;
            let bias: BTreeMap<u32, f32> = input.sampling.logit_bias.iter().copied().collect();
            let mut allowed = input.sampling.allowed_token_ids.clone();
            if let Some(allowed) = &mut allowed {
                allowed.sort_unstable();
                allowed.dedup();
            }
            let penalty_history = if uses_penalties(&input.sampling) {
                let mut history_tokens = Vec::with_capacity(generated_len);
                history_tokens.extend_from_slice(prior_generated);
                history_tokens.extend_from_slice(recent_generated);
                history_tokens
            } else {
                Vec::new()
            };
            Some(NewSlot {
                slot,
                history: penalty_history,
                bias: bias.into_iter().collect(),
                allowed,
                context,
            })
        };
        // A row that starts the request on its slot, or continues it after a resumption, from
        // a cached prefix of overwritten contexts first restores the checkpoint it ends at.
        let restore = entry.binding.restore;

        let columns = &batch.columns;
        let index = u32::try_from(columns.rows.calls.len()).ok()?;
        let first = u32::try_from(columns.input_ids.len()).ok()?;
        let seq_len = i32::try_from(end).ok()?;
        let query_end = i32::try_from(first.checked_add(tokens)?).ok()?;
        let logits_row = if row.samples {
            i32::try_from(index).ok()?
        } else {
            -1
        };
        let slot_column = i32::try_from(slot).ok()?;

        // The image blocks the machine says the row encodes, whole in its staged positions.
        let vision = if row.encodes.is_empty() {
            Vec::new()
        } else {
            let encoded: Vec<ImageBlock> = entry
                .images
                .iter()
                .filter(|block| row.encodes.iter().any(|input| input.offset == block.offset))
                .cloned()
                .collect();
            if encoded.len() != row.encodes.len() {
                return None;
            }
            images::vision_rows(&encoded, row.staged?, first)?
        };
        let page_size = page_size(capacity);
        let max_kv_len = capacity.max_model_len;
        let calls = columns.rows.calls.len();

        // Everything is stated: the row joins the batch directly without per-row scratch vectors.
        let columns = &mut batch.columns;
        columns.rows.calls.push(Row {
            slot,
            function: batch.function.clone(),
            cache_group: 0,
            rows: index..index + 1,
        });
        columns.rows.positions.reserve(ids_len);
        columns.rows.cache_positions.reserve(ids_len);
        columns.input_ids.reserve(ids_len);
        match row.staged {
            Some((from, to)) => {
                for position in from..to {
                    let token = written(position)?;
                    let pos = rotary_of(position)?;
                    columns.input_ids.push(token as i32);
                    columns.rows.positions.push(pos);
                    columns.rows.cache_positions.push(position as i32);
                }
            }
            None => {
                columns
                    .input_ids
                    .resize(columns.input_ids.len() + ids_len, 0);
                for position in first_position..end_position {
                    let pos = rotary_of(position)?;
                    columns.rows.positions.push(pos);
                    columns.rows.cache_positions.push(position as i32);
                }
            }
        }
        columns.rows.seq_lens.push(seq_len);
        if columns.rows.query_offsets.is_empty() {
            columns.rows.query_offsets.push(0);
        }
        columns.rows.query_offsets.push(query_end);
        columns.rows.logits_rows.push(logits_row);
        columns.slots.push(slot_column);
        columns.parameters.extend(parameters(&input.sampling));
        columns.draws.push(draw);
        columns.page_size = page_size;
        columns.max_kv_len = max_kv_len;
        put_one(&mut columns.following, calls, following, -1);
        if targets.is_empty() {
            put_absent(&mut columns.targets, first as usize, ids_len, -1);
        } else {
            put(&mut columns.targets, first as usize, targets, -1);
        }
        put_one(&mut columns.penalties, calls, penalties, false);
        put_one(&mut columns.biased, calls, biased, false);
        put_one(&mut columns.banned, calls, banned, Vec::new());
        put_one(&mut columns.ban_masks, calls, ban_mask, Vec::new());
        // A row that continues a cached prefix of overwritten contexts first restores the
        // checkpoint the prefix ends at into the request's live page.
        if let Some(position) = restore {
            columns.state_copies.push(StateCopy { slot, position });
        }
        columns.vision.extend(vision);
        batch.requests.push(id);
        batch.new_slots.extend(new_slot);
        Some(())
    }

    /// Completes a batch: stamps the generation it is assembled for and the step values its ranks
    /// read, orders its new slots, states the shape that selects its bucket, and checks it
    /// ([`ScheduleOutput::check`]).
    ///
    /// A prefill batch is served by the writing variant when no row samples, greedily when every
    /// row that samples is greedy, and with a draw otherwise; a decode or a verification batch
    /// greedily only when every row is.
    ///
    /// # Errors
    ///
    /// The first rule of the batch [`ScheduleOutput::check`] finds broken.
    fn seal(&self, batch: &mut ScheduleOutput) -> Result<(), SealError> {
        batch.kernels = self.policy.generations.kernels();
        batch.schedule = self.policy.generations.schedule();
        batch.revision = self.policy.budget.revision;
        batch.copy_budget = self.policy.budget.copy_budget;
        batch.new_slots.sort_unstable_by_key(|new| new.slot);
        batch.shape = self.shape(batch)?;
        batch.check().map_err(SealError::Validation)
    }

    /// The shape of [`Scheduler::seal`]; fails immediately if the group or function is unknown
    /// rather than silently leaving a default [`Shape`].
    fn shape(&self, batch: &ScheduleOutput) -> Result<Shape, SealError> {
        let columns = &batch.columns;

        // A row is greedy only when its temperature is zero and nothing shapes its logits
        // (penalties, a bias, bans) and it reports no scores.
        let greedy = |row: usize| {
            let base = row * PARAMETERS;
            let parameter = |offset: u32, absent: f32| {
                columns
                    .parameters
                    .get(base + offset as usize)
                    .copied()
                    .unwrap_or(absent)
            };
            parameter(TEMPERATURE, 0.0) == 0.0
                && parameter(REPETITION_PENALTY, 1.0) == 1.0
                && parameter(FREQUENCY_PENALTY, 0.0) == 0.0
                && parameter(PRESENCE_PENALTY, 0.0) == 0.0
                && parameter(LOGPROBS, 0.0) == 0.0
                && !columns.biased.get(row).copied().unwrap_or(false)
                && columns.banned.get(row).is_none_or(Vec::is_empty)
                && columns.ban_masks.get(row).is_none_or(Vec::is_empty)
        };
        let mut any_sampling = false;
        let mut all_sampling_greedy = true;
        for row in 0..columns.rows() {
            if columns
                .rows
                .logits_rows
                .get(row)
                .is_some_and(|logits| *logits >= 0)
            {
                any_sampling = true;
                if !greedy(row) {
                    all_sampling_greedy = false;
                }
            }
        }

        let capacity = &self
            .group(batch.group)
            .ok_or(SealError::UnknownGroup)?
            .capacity;
        let function = batch.function.as_ref();
        let scores = columns.targets.iter().any(|target| *target >= 0);
        let mode = if capacity.is_ingest(function) {
            if scores {
                StepMode::PREFILL_SCORED
            } else if !any_sampling {
                StepMode::PREFILL_WRITE
            } else if all_sampling_greedy {
                StepMode::PREFILL_GREEDY
            } else {
                StepMode::PREFILL_OUTPUT
            }
        } else if capacity.is_progress(function) {
            if (0..columns.rows()).all(greedy) {
                StepMode::DECODE_GREEDY
            } else {
                StepMode::DECODE_SAMPLED
            }
        } else {
            return Err(SealError::UnservedFunction);
        };
        Ok(Shape {
            function: batch.function.clone(),
            mode,
            rows: u32::try_from(columns.rows()).map_err(|_| SealError::DimensionOverflow)?,
            tokens: u32::try_from(columns.tokens()).map_err(|_| SealError::DimensionOverflow)?,
            extent: BatchExtent::None,
        })
    }
}

/// Whether the logical concatenation `prior ++ recent` ends with `suffix`, without allocating.
fn slices_end_with(prior: &[u32], recent: &[u32], suffix: &[u32]) -> bool {
    if suffix.len() <= recent.len() {
        return recent.ends_with(suffix);
    }
    let from_prior = suffix.len() - recent.len();
    from_prior <= prior.len()
        && recent == &suffix[from_prior..]
        && prior.ends_with(&suffix[..from_prior])
}

/// The tokens a request sampling with `sampling` may not sample after its `prior ++ recent`
/// generated tokens, `count` of them generated in all (those in flight included): its
/// end-of-sequence tokens `eos` while it is under its `min_tokens` floor, and the last token of
/// every bad word whose prefix the generated tokens end with (vLLM's `apply_bad_words`, over the
/// output alone). Sorted and deduplicated.
pub(super) fn banned_tokens(
    sampling: &SamplingParams,
    eos: &[u32],
    prior: &[u32],
    recent: &[u32],
    count: usize,
) -> Vec<u32> {
    let mut banned = Vec::new();
    if count < sampling.min_tokens {
        if !sampling.ignore_eos {
            banned.extend_from_slice(eos);
        }
        banned.extend_from_slice(&sampling.stop_token_ids);
    }
    for word in &sampling.bad_words_ids {
        let Some((&last, prefix)) = word.split_last() else {
            continue;
        };
        if slices_end_with(prior, recent, prefix) {
            banned.push(last);
        }
    }
    banned.sort_unstable();
    banned.dedup();
    banned
}

/// The sampler's parameter columns of one row, in the sampler's order: temperature, top-k,
/// top-p, min-p, the repetition, frequency and presence penalties, and the log-probabilities it
/// reports (`hlse::sampling::parameters::LOGPROBS`).
fn parameters(sampling: &SamplingParams) -> [f32; PARAMETERS] {
    let logprobs = if sampling.generated_logprobs_requested() {
        sampling.n_logprobs as f32 + 1.0
    } else {
        0.0
    };
    let mut values = [0.0; PARAMETERS];
    values[TEMPERATURE as usize] = sampling.temperature;
    values[TOP_K as usize] = sampling.top_k as f32;
    values[TOP_P as usize] = sampling.top_p;
    values[MIN_P as usize] = sampling.min_p;
    values[REPETITION_PENALTY as usize] = sampling.repetition_penalty;
    values[FREQUENCY_PENALTY as usize] = sampling.frequency_penalty;
    values[PRESENCE_PENALTY as usize] = sampling.presence_penalty;
    values[LOGPROBS as usize] = logprobs;
    values
}

/// Whether a request's token-count penalties shape its selection (vLLM's
/// `SamplingParams::uses_penalties`).
fn uses_penalties(sampling: &SamplingParams) -> bool {
    sampling.repetition_penalty != 1.0
        || sampling.frequency_penalty != 0.0
        || sampling.presence_penalty != 0.0
}

/// The page size in tokens a token batch states: the block size of the model's first cache group
/// of key and value rows, or of its first cache group; 0 for a group that holds no cache.
fn page_size(capacity: &Capacity) -> u32 {
    let groups = &capacity.cache_groups;
    groups
        .iter()
        .find(|(kind, _)| kind.required_rows())
        .or(groups.first())
        .map_or(0, |(_, block)| *block)
}

/// Appends `values` to an optional column of `before` entries: the column stays empty while every
/// value is `absent`, and is filled with `absent` up to `before` once one is not.
fn put<T: Clone + PartialEq>(column: &mut Vec<T>, before: usize, values: Vec<T>, absent: T) {
    if column.is_empty() && values.iter().all(|value| *value == absent) {
        return;
    }
    column.resize(before, absent);
    column.extend(values);
}

/// Single-element variant of [`put`] avoiding a temporary one-element `Vec` allocation per row.
fn put_one<T: Clone + PartialEq>(column: &mut Vec<T>, before: usize, value: T, absent: T) {
    if column.is_empty() && value == absent {
        return;
    }
    column.resize(before, absent);
    column.push(value);
}

/// Appends `count` copies of `absent` to an optional column without allocating a scratch `Vec`.
fn put_absent<T: Clone>(column: &mut Vec<T>, before: usize, count: usize, absent: T) {
    if column.is_empty() {
        return;
    }
    column.resize(before.saturating_add(count), absent);
}

/// A position's rotary position: its own, or its logical place among the request's images
/// (`images`, the request's image blocks).
fn rotary(images: &[ImageBlock], position: usize) -> Option<i32> {
    if images.is_empty() {
        i32::try_from(position).ok()
    } else {
        i32::try_from(images::rotary(images, position)).ok()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn banned_tokens_matches_bad_words_across_prior_and_recent_slices() {
        let sampling = SamplingParams {
            min_tokens: 5,
            bad_words_ids: vec![vec![10, 20, 30, 99], vec![30, 77], vec![88]],
            ..Default::default()
        };

        let banned = banned_tokens(&sampling, &[2], &[10, 20], &[30], 3);
        assert_eq!(banned, vec![2, 77, 88, 99]);

        let after_min = banned_tokens(&sampling, &[2], &[10, 20], &[30], 5);
        assert_eq!(after_min, vec![77, 88, 99]);

        let mismatch = banned_tokens(&sampling, &[2], &[10, 21], &[30], 5);
        assert_eq!(mismatch, vec![77, 88]);
    }
}

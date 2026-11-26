//! The rows of a launched step: each `LaunchRow` of a group's `Launch` becomes one row of a token
//! batch of its function ([`Scheduler::token_batch`]), and the batch leaves with the generation
//! and the shape that selects its bucket ([`Scheduler::seal`]).
//!
//! A row states what the machine launched and nothing it decided here: its slot (the device slot
//! of the request's owner, which its `Attached` stated), its positions `[base, base + bound)`,
//! and either the prompt tokens the host stages (`LaunchRow::staged`) or nothing to stage, the
//! row continuing from the slot's progress on the device (a decode, a verification), whose host
//! values only state where the scheduler expects it to start. The workers find every page through
//! their device tables, which the pool's placements entered before the launch (E1).
//!
//! What a row reads of the request is immutable (its sampling parameters, its prompt) or the
//! machine's record (the tokens `Requests` committed, for the bans and the penalties' history).
//!
//! A row of a request with images rotates each position from its logical place
//! (`images::rotary`), and a prompt chunk names the image blocks the machine says it encodes
//! (`LaunchRow::encodes`) as the batch's vision rows, each with its image: the runner encodes
//! them before the forward, which reads their rows in place of the block's tokens.

use std::collections::BTreeMap;

use evoserve::sampling::parameters::{PARAMETER_COLUMNS, TEMPERATURE};
use evoserve_core::serving::LaunchRow;
use proto::request::{RequestId, SamplingParams};
use storage::runtime::GroupId;

use crate::batch::philox::{DrawAddress, request_sampling_key};
use crate::batch::{
    Batch, BatchId, Capacity, Extent, NewSlot, Row, Shape, StateCopy, StepMode, ValidationResult,
};

use super::{Scheduler, images};

/// The sampler's parameter columns of one row.
const PARAMETERS: usize = PARAMETER_COLUMNS as usize;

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
    ) -> Result<Batch, usize> {
        let function: std::borrow::Cow<'static, str> = function.to_owned().into();
        let mut batch = Batch {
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
                extent: Extent::None,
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
        if self.seal(&mut batch).is_err() {
            return Err(0);
        }
        // The batch starts each request's sampling state on its slot and restores its state:
        // its later rows on the group continue them.
        for row in rows {
            if let Some(entry) = self.cache.get_mut(&RequestId(row.request)) {
                entry.seen = true;
                entry.restore = None;
                if let Some((_, to)) = row.staged {
                    entry.scored = entry.scored.max(to);
                }
            }
        }
        Ok(batch)
    }

    /// Appends `row` to `batch`; `None`, with the batch unchanged, when the row cannot be stated.
    fn append_row(&self, batch: &mut Batch, row: &LaunchRow) -> Option<()> {
        let id = RequestId(row.request);
        let capacity = &self.group(batch.group)?.capacity;
        let entry = self.cache.get(&id)?;
        let (owner, _) = entry.owner?;
        let slot = self.pair.slot_of(owner)?;
        let record = self.serving.requests().get(row.request)?;
        let input = &entry.input;

        // The record's tokens: its prompt, then what it generated here. A resumed request's
        // rows stage its whole record from the host, the generated tokens among them.
        let mut written: Vec<u32> = record.prompt.clone();
        written.extend_from_slice(&record.generated);

        // A row continued from the device starts where the request's progress stands when it
        // runs: past the positions the machine counts committed and on the device before it.
        // The machine states the base it picked the step at, which a verification picked
        // before an earlier one landed with drafts rejected has passed: the landing takes the
        // later steps back to the committed positions, and the device writes from there.
        let start = match row.staged {
            Some(_) => row.base,
            None => self.serving.view(row.request).map_or(row.base, |view| {
                let progress = view.computed.saturating_add(view.in_flight);
                progress.saturating_sub(row.bound).min(row.base)
            }),
        };
        let end = start.checked_add(row.bound)?;
        // A position's rotary position: its own, or its logical place among the request's images.
        let rotary_of = |position: usize| {
            if entry.images.is_empty() {
                i32::try_from(position).ok()
            } else {
                i32::try_from(images::rotary(&entry.images, position)).ok()
            }
        };
        let (ids, rotary): (Vec<i32>, Vec<i32>) = match row.staged {
            // A prompt chunk stages its tokens at their positions.
            Some((from, to)) => {
                let tokens = written.get(from..to)?;
                let ids = tokens
                    .iter()
                    .map(|token| i32::try_from(*token).ok())
                    .collect::<Option<Vec<_>>>()?;
                let rotary = (from..to).map(rotary_of).collect::<Option<Vec<_>>>()?;
                (ids, rotary)
            }
            // A row continued from the device states where it is expected to start.
            None => {
                let rotary = (start..end).map(rotary_of).collect::<Option<Vec<_>>>()?;
                (vec![0; row.bound], rotary)
            }
        };
        let tokens = u32::try_from(ids.len()).ok()?;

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
                        input.prompt_token_ids.get(position + 1)
                    } else if position + 1 < text_end
                        && !in_block(position)
                        && !in_block(position + 1)
                    {
                        written.get(position + 1)
                    } else {
                        None
                    };
                    match next {
                        Some(&token) if position >= entry.scored => {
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
            Some((_, to)) if !row.samples => written
                .get(to)
                .and_then(|token| i32::try_from(*token).ok())
                .unwrap_or(-1),
            _ => -1,
        };

        // The request's output so far: what it generated before it came to this engine (the tail
        // of the machine's prompt), then what the machine committed here.
        let mut generated = input.generated_token_ids.clone();
        generated.extend_from_slice(&record.generated);

        // The tokens the row may not sample: the end-of-sequence tokens under the `min_tokens`
        // floor, counted with the positions past the record its steps in flight may commit, and
        // the last token of each bad word the generated tokens end with.
        let ahead = start.saturating_sub(record.prompt.len().max(record.computed()));
        let banned = if row.samples {
            banned_tokens(
                &input.sampling,
                &capacity.eos_token_ids,
                &generated,
                generated.len().saturating_add(ahead),
            )
        } else {
            Vec::new()
        };

        // Each row draws at the position of the token it samples, in its request's stream.
        let draw = DrawAddress {
            key: request_sampling_key(input.sampling.seed, 0, row.request, 0),
            position: u64::try_from(end).ok()?,
        };
        let penalties = row.samples && uses_penalties(&input.sampling);
        let biased =
            !input.sampling.logit_bias.is_empty() || input.sampling.allowed_token_ids.is_some();

        // The request's first row on the group starts its sampling state there: the tokens its
        // penalties count, its bias row, and the token ids before the row its model reads.
        let new_slot = if entry.seen {
            None
        } else {
            let history = capacity.token_history as usize;
            let mut before = written.clone();
            before.truncate(start);
            let context = before[before.len().saturating_sub(history)..].to_vec();
            let bias: BTreeMap<u32, f32> = input.sampling.logit_bias.iter().copied().collect();
            let mut allowed = input.sampling.allowed_token_ids.clone();
            if let Some(allowed) = &mut allowed {
                allowed.sort_unstable();
                allowed.dedup();
            }
            Some(NewSlot {
                slot,
                history: if uses_penalties(&input.sampling) {
                    generated
                } else {
                    Vec::new()
                },
                bias: bias.into_iter().collect(),
                allowed,
                context,
            })
        };
        // A row that starts the request on its slot, or continues it after a resumption, from
        // a cached prefix of overwritten contexts first restores the checkpoint it ends at.
        let restore = entry.restore;

        let columns = &batch.columns;
        let index = u32::try_from(columns.rows.calls.len()).ok()?;
        let first = u32::try_from(columns.input_ids.len()).ok()?;
        // The cache positions are the row's own record positions; an image's rows share a rotary
        // position but take a cache position each.
        let (first_position, end_position) = row.staged.unwrap_or((start, end));
        let cache_positions = (first_position..end_position)
            .map(|position| i32::try_from(position).ok())
            .collect::<Option<Vec<_>>>()?;
        let seq_len = i32::try_from(end).ok()?;
        let query_end = i32::try_from(first.checked_add(tokens)?).ok()?;
        let logits_row = if row.samples {
            i32::try_from(index).ok()?
        } else {
            -1
        };
        let slot_column = i32::try_from(slot).ok()?;

        // The image blocks the machine says the row encodes, whole in its staged positions.
        let encoded: Vec<images::ImageBlock> = entry
            .images
            .iter()
            .filter(|block| row.encodes.iter().any(|input| input.offset == block.offset))
            .cloned()
            .collect();
        if encoded.len() != row.encodes.len() {
            return None;
        }
        let vision = match row.staged {
            Some(staged) => images::vision_rows(&encoded, staged, first)?,
            None if encoded.is_empty() => Vec::new(),
            None => return None,
        };
        let page_size = page_size(capacity);
        let max_kv_len = capacity.max_model_len;
        let calls = columns.rows.calls.len();

        // Everything is stated: the row joins the batch.
        let columns = &mut batch.columns;
        columns.rows.calls.push(Row {
            slot,
            function: batch.function.clone(),
            cache_group: 0,
            rows: index..index + 1,
        });
        columns.rows.positions.extend(rotary);
        columns.rows.cache_positions.extend(cache_positions);
        columns.rows.seq_lens.push(seq_len);
        if columns.rows.query_offsets.is_empty() {
            columns.rows.query_offsets.push(0);
        }
        columns.rows.query_offsets.push(query_end);
        columns.rows.logits_rows.push(logits_row);
        let ids_len = ids.len();
        columns.input_ids.extend(ids);
        columns.slots.push(slot_column);
        columns.parameters.extend(parameters(&input.sampling));
        columns.draws.push(draw);
        columns.page_size = page_size;
        columns.max_kv_len = max_kv_len;
        put(&mut columns.following, calls, vec![following], -1);
        if targets.is_empty() {
            put(&mut columns.targets, first as usize, vec![-1; ids_len], -1);
        } else {
            put(&mut columns.targets, first as usize, targets, -1);
        }
        put(&mut columns.penalties, calls, vec![penalties], false);
        put(&mut columns.biased, calls, vec![biased], false);
        put(&mut columns.banned, calls, vec![banned], Vec::new());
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
    /// ([`Batch::check`]).
    ///
    /// A prefill batch is served by the writing variant when no row samples, greedily when every
    /// row that samples is greedy, and with a draw otherwise; a decode or a verification batch
    /// greedily only when every row is.
    ///
    /// # Errors
    ///
    /// The first rule of the batch [`Batch::check`] finds broken.
    fn seal(&self, batch: &mut Batch) -> ValidationResult<()> {
        batch.kernels = self.generations.kernels();
        batch.schedule = self.generations.schedule();
        batch.revision = self.budget.revision;
        batch.copy_budget = self.budget.copy_budget;
        batch.new_slots.sort_unstable_by_key(|new| new.slot);
        if let Some(shape) = self.shape(batch) {
            batch.shape = shape;
        }
        batch.check()
    }

    /// The shape of [`Scheduler::seal`]; `None` for a function the group serves no token step of.
    fn shape(&self, batch: &Batch) -> Option<Shape> {
        let columns = &batch.columns;

        // A row is greedy only when its temperature is zero and nothing shapes its logits
        // (penalties, a bias, bans) and it reports no scores.
        let greedy = |row: usize| {
            let base = row * PARAMETERS;
            let parameter = |offset: usize, absent: f32| {
                columns
                    .parameters
                    .get(base + offset)
                    .copied()
                    .unwrap_or(absent)
            };
            parameter(TEMPERATURE as usize, 0.0) == 0.0
                && parameter(4, 1.0) == 1.0
                && parameter(5, 0.0) == 0.0
                && parameter(6, 0.0) == 0.0
                && parameter(7, 0.0) == 0.0
                && !columns.biased.get(row).copied().unwrap_or(false)
                && columns.banned.get(row).is_none_or(Vec::is_empty)
        };
        let sampling: Vec<usize> = (0..columns.rows())
            .filter(|row| {
                columns
                    .rows
                    .logits_rows
                    .get(*row)
                    .is_some_and(|row| *row >= 0)
            })
            .collect();

        let capacity = &self.group(batch.group)?.capacity;
        let function = batch.function.as_ref();
        let scores = columns.targets.iter().any(|target| *target >= 0);
        let mode = if capacity.is_ingest(function) {
            if scores {
                StepMode::PREFILL_SCORED
            } else if sampling.is_empty() {
                StepMode::PREFILL_WRITE
            } else if sampling.iter().all(|row| greedy(*row)) {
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
            return None;
        };
        Some(Shape {
            function: batch.function.clone(),
            mode,
            rows: u32::try_from(columns.rows()).ok()?,
            tokens: u32::try_from(columns.tokens()).ok()?,
            extent: Extent::None,
        })
    }
}

/// The tokens a request sampling with `sampling` may not sample after its `generated` tokens,
/// `count` of them generated in all (those in flight included): its end-of-sequence tokens `eos`
/// while it is under its `min_tokens` floor, and the last token of every bad word whose prefix
/// the generated tokens end with (vLLM's `apply_bad_words`, over the output alone). Sorted and
/// deduplicated.
pub(super) fn banned_tokens(
    sampling: &SamplingParams,
    eos: &[u32],
    generated: &[u32],
    count: usize,
) -> Vec<u32> {
    let mut banned = Vec::new();
    if count < sampling.min_tokens {
        banned.extend_from_slice(eos);
    }
    for word in &sampling.bad_words_ids {
        let Some((&last, prefix)) = word.split_last() else {
            continue;
        };
        if generated.ends_with(prefix) {
            banned.push(last);
        }
    }
    banned.sort_unstable();
    banned.dedup();
    banned
}

/// The sampler's parameter columns of one row, in the sampler's order: temperature, top-k,
/// top-p, min-p, the repetition, frequency and presence penalties, and the log-probabilities it
/// reports (`evoserve::sampling::parameters::LOGPROBS`).
fn parameters(sampling: &SamplingParams) -> [f32; PARAMETERS] {
    let logprobs = if sampling.generated_logprobs_requested() {
        sampling.n_logprobs as f32 + 1.0
    } else {
        0.0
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
        .map_or(0, |&(_, block)| block)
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

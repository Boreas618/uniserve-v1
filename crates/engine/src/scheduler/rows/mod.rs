//! The rows of a step's batches (`specs/scheduler-design.md` §2.3, §3.4, §7.1, §7.2): a request's
//! call joins the batch of its group and phase as one token row ([`Scheduler::push_token_rows`])
//! or one media row ([`Scheduler::push_media_row`]), and a batch leaves the step with its
//! generation and the shape that selects its bucket ([`Scheduler::seal`]).
//!
//! A row carries a slot, positions and inputs, never a unit or a run: a token's cache position
//! in its request, a recurrent-state checkpoint's position in the request's state table, an
//! encoder output's position in its encoder-output table and a media product's position in its
//! product table. The workers find every block through their device block tables.

#[cfg(test)]
mod tests;

use std::collections::BTreeMap;
use std::iter;
use std::ops::Range;
use std::sync::Arc;

use crate::batch::ValidationResult;
use crate::batch::philox::{DrawAddress, request_sampling_key};
use crate::batch::{
    Batch, Columns, DraftWork, Extent, MediaRow, NewSlot, Phase, Row, Shape, StateCopy, Variant,
    VisionRows,
};
use proto::module::commit::{self, COMMIT_FIELDS};
use proto::module::sampler::{PARAMETER_COLUMNS, TEMPERATURE};
use proto::request::{
    DiffusionRequest, GenerationRequest, ImageEncoder, RequestId, SamplingParams,
};

use super::group::variants;
use super::kv::{kept_for, restored};
use super::{Request, Scheduler};

/// The sampler's parameter columns of one row.
const PARAMETERS: usize = PARAMETER_COLUMNS as usize;

impl Scheduler {
    /// Appends request `id`'s call of the token phase `phase` to `batch`, the batch of its group
    /// and phase: one row of `tokens` tokens, and the request's [`NewSlot`] when the group has
    /// not served it before.
    #[must_use]
    pub(super) fn push_token_rows(
        &mut self,
        batch: &mut Batch,
        id: RequestId,
        phase: Phase,
        tokens: u32,
    ) -> bool {
        let Some(started) = self.append_token_row(batch, id, phase, tokens) else {
            return false;
        };

        // The batch starts the request's sampling state on its slot; its later rows on the group
        // continue it.
        if started && let Some(request) = self.requests.get_mut(&id) {
            request.mark_group_seen(batch.group);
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
        phase: Phase,
        tokens: u32,
    ) -> Option<bool> {
        let request = self.requests.get(&id)?;
        let input = request.generation()?;
        let group = self.group(batch.group)?;
        let (slot, seen) = request.slot_and_seen_on(batch.group)?;
        if slot == 0 || tokens == 0 {
            return None;
        }

        let prompt = request.num_prompt_tokens();
        let (start, context_tokens, writes) = match phase {
            Phase::Prefill => (request.num_computed_tokens(), tokens, true),
            Phase::Decode if tokens == 1 => (request.num_computed_tokens(), 1, true),
            Phase::Verify => (request.num_computed_tokens(), 1, true),
            Phase::Refill => (request.num_draft_tokens(), tokens, false),
            _ => return None,
        };
        let end = start.checked_add(tokens)?;
        if phase == Phase::Prefill && end > prompt {
            return None;
        }

        let bos = group.bos_token_id();
        let (mut ids, mut rotary, mut vision) = (Vec::new(), Vec::new(), Vec::new());
        let range = start..start.checked_add(context_tokens)?;
        let (mut after, text_end, cut) =
            context(request, range, bos, &mut ids, &mut rotary, &mut vision)?;
        let drafts = (tokens - context_tokens) as usize;
        for &draft in request.spec_tokens(drafts)? {
            ids.push(i32::try_from(draft).ok()?);
            rotary.push(i32::try_from(after).ok()?);
            after = after.checked_add(1)?;
        }

        if cut
            || (phase == Phase::Refill && !vision.is_empty())
            || (phase != Phase::Decode && ids.contains(&-1))
        {
            return None;
        }

        let image_end = ends_with_image(input);
        let samples = match phase {
            Phase::Decode | Phase::Verify => true,
            Phase::Prefill => end == prompt && !image_end,
            _ => false,
        };
        let generated = request.generated_ids();

        let banned = if samples {
            let in_flight = request.in_flight(Phase::Decode);
            banned_tokens(
                &input.sampling,
                group.eos_token_ids(),
                generated,
                generated.len() + in_flight as usize,
                &[],
            )
        } else {
            Vec::new()
        };

        let mut targets = vec![-1; tokens as usize];
        if phase == Phase::Prefill
            && input.sampling.prompt_logprobs_requested()
            && vision.is_empty()
        {
            let next = match input.prompt_token_ids.get(text_end) {
                Some(&token) => i32::try_from(token).ok()?,
                None => -1,
            };
            targets = ids.iter().skip(1).copied().chain([next]).collect();
        }

        let speculates = self.config.draft_tokens > 0
            && group.cache_groups().iter().any(|(kind, _)| kind.is_draft());
        let proposals = if request.num_draft_tokens() >= start {
            u32::try_from(self.config.draft_tokens).ok()?
        } else {
            0
        };
        let draft = match phase {
            Phase::Prefill if speculates => DraftWork {
                proposals: if end == prompt { proposals } else { 0 },
                lookahead: if end < prompt {
                    lookahead(request, end, bos)
                } else {
                    None
                },
                refill: None,
            },
            Phase::Verify => DraftWork {
                proposals,
                lookahead: None,
                refill: None,
            },
            Phase::Refill => DraftWork {
                proposals: 0,
                lookahead: Some(lookahead(request, end, bos)?),
                refill: Some(start),
            },
            _ => DraftWork::default(),
        };

        let (mut restore, mut keep) = (None, None);
        if let (Some(block), Some(interval)) = (group.state_block(), group.state_interval()) {
            if !seen && start > 0 {
                restore = Some(restored(request, start, block)?);
            }
            keep = kept_for(request, phase, (start, end), block, interval);
        }

        let draw = DrawAddress {
            key: request_sampling_key(input.sampling.seed, 0, id.0, 0),
            position: u64::from(after),
        };
        let drawn =
            request.completed_count(Phase::Decode) + u32::from(start >= prompt && !image_end);

        let mode = match phase {
            Phase::Decode => commit::mode::DECODE,
            Phase::Verify => commit::mode::VERIFY,
            Phase::Prefill if samples => commit::mode::EXPLICIT,
            _ => commit::mode::CACHE,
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

        let (logical, sampling, visible) = match mode {
            commit::mode::EXPLICIT => (i64::from(after), i64::from(drawn) + 1, 0),
            commit::mode::VERIFY => (i64::from(*rotary.first()?), i64::from(drawn), start.into()),
            _ => (0, 0, 0),
        };
        let mut cells = [0_i64; COMMIT_FIELDS];
        cells[commit::column::SLOT] = i64::from(slot);
        cells[commit::column::MODE] = mode;
        cells[commit::column::TASK] = task;
        cells[commit::column::CACHE_LENGTH] = match phase {
            Phase::Prefill => i64::from(end),
            Phase::Refill => i64::from(request.num_computed_tokens()),
            _ => 0,
        };
        cells[commit::column::LOGICAL] = logical;
        cells[commit::column::SAMPLING] = sampling;
        cells[commit::column::VISIBLE] = visible;
        cells[commit::column::PENALTIES] = i64::from(samples && uses_penalties(&input.sampling));

        let new_slot = if seen {
            None
        } else {
            let range = start.saturating_sub(group.token_history())..start;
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
            kind: phase,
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
        columns.page_size = group.page_size();
        columns.max_kv_len = group.max_model_len();

        put(&mut columns.checkpoints, calls, vec![checkpoint], 0);
        if let Some(position) = restore {
            columns.state_copies.push(StateCopy { slot, position });
        }
        put(
            &mut columns.drafts,
            calls,
            vec![draft],
            DraftWork::default(),
        );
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

    /// Appends request `id`'s call of the media phase `phase` to `batch`.
    #[must_use]
    pub(super) fn push_media_row(&self, batch: &mut Batch, id: RequestId, phase: Phase) -> bool {
        let Some(request) = self.requests.get(&id) else {
            return false;
        };
        let Some(slot) = request.slot_on(batch.group).filter(|slot| *slot != 0) else {
            return false;
        };

        let row = if let Some(input) = request.generation() {
            image_row(request, input, phase, slot)
        } else if let Some(input) = request.video() {
            self.video_row(request, input, phase, slot)
        } else {
            None
        };
        let Some(row) = row else {
            return false;
        };

        // A text encoding reads its prompt as one row of token columns.
        if phase == Phase::TextEncode
            && let Some(input) = request.video()
            && push_prompt(&mut batch.columns, &input.prompt_token_ids).is_none()
        {
            return false;
        }
        batch.requests.push(id);
        batch.media.push(row);
        true
    }

    /// The media row of a video request's next call of `phase` on slot `slot`.
    fn video_row(
        &self,
        request: &Request,
        input: &DiffusionRequest,
        phase: Phase,
        slot: u32,
    ) -> Option<MediaRow> {
        let index = request.scheduled_count(phase);
        if matches!(
            phase,
            Phase::Prefill | Phase::Decode | Phase::Verify | Phase::Refill
        ) {
            return None;
        }

        let step = request.scheduled_count(Phase::Denoise);
        let steps = request
            .placement_of(Phase::Denoise)
            .and_then(|group| self.group(group))
            .map_or(0, |group| request.denoise_steps(group));
        let (named, read) = request.results(phase, index, &self.groups);
        let unit = request.round_units(phase, index, &self.groups).start;
        let mux_rounds =
            u32::from(phase == Phase::Mux && request.completed_count(Phase::VideoEncode) > index);

        Some(MediaRow {
            request: request.id(),
            slot,
            conditioning: input.conditioning.clone(),
            media: if phase == Phase::MediaRead {
                input.media.clone()
            } else {
                Vec::new()
            },
            step,
            steps,
            seed: input.sampling.seed,
            width: input.sampling.width,
            height: input.sampling.height,
            frames: input.sampling.num_frames,
            rounds: mux_rounds,
            unit,
            rank: None,
            image: None,
            results: named,
            reads: read,
        })
    }

    /// Completes a batch the step formed: stamps the generation it is assembled for, orders its
    /// new slots, states the shape that selects its bucket, and checks it ([`Batch::check`]).
    pub(super) fn seal(&self, batch: &mut Batch) -> ValidationResult<()> {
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

    /// The shape of [`Scheduler::seal`]; `None` for a batch that names no phase.
    fn shape(&self, batch: &Batch) -> Option<Shape> {
        let columns = &batch.columns;

        let greedy = |row: usize| {
            columns
                .parameters
                .get(row * PARAMETERS + TEMPERATURE as usize)
                .is_none_or(|temperature| *temperature == 0.0)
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

        let variant = match batch.phase {
            Phase::Prefill | Phase::Refill if scores => Variant::PrefillScored,
            Phase::Prefill | Phase::Refill if sampling.is_empty() => Variant::PrefillWrite,
            Phase::Prefill | Phase::Refill if greedy_endings => Variant::PrefillGreedy,
            Phase::Prefill | Phase::Refill => Variant::PrefillOutput,
            Phase::Decode if greedy_rows => Variant::DecodeGreedy,
            Phase::Decode => Variant::DecodeSampled,
            Phase::Verify if greedy_rows => Variant::VerifyGreedy,
            Phase::Verify => Variant::VerifySampled,
            phase => *variants(phase).first()?,
        };

        let extent = if variant.media() {
            batch
                .requests
                .first()
                .and_then(|id| self.requests.get(id))
                .and_then(Request::video_extent)
                .unwrap_or(Extent::None)
        } else {
            Extent::None
        };
        let rows = if variant.media() {
            batch.media.len()
        } else {
            columns.rows()
        };
        Some(Shape {
            rows: u32::try_from(rows).ok()?,
            tokens: u32::try_from(columns.tokens()).ok()?,
            variant,
            extent,
        })
    }
}

/// The tokens a request sampling with `sampling` may not sample after its `generated` tokens.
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
/// `range`, and each image block the range holds whole.
fn context(
    request: &Request,
    range: Range<u32>,
    bos: u32,
    ids: &mut Vec<i32>,
    rotary: &mut Vec<i32>,
    vision: &mut Vec<VisionRows>,
) -> Option<(u32, usize, bool)> {
    let input = request.generation()?;
    let prompt = input.prompt_token_ids.len() + input.generated_token_ids.len();
    let output = request.output_slice()?;

    let (mut cache, mut logical, mut written, mut block) = (0_u32, 0_u32, 0_usize, 0_usize);
    let mut end = None;
    let mut cut = false;

    let images = &input.multimodal_inputs.images;
    for image in images.iter().map(Some).chain(iter::once(None)) {
        let until = image.map_or(prompt, |image| image.position as usize);
        let from = usize::try_from(cache).ok()?;
        let segment = request.token_slice(from..from.checked_add(until.checked_sub(written)?)?)?;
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
                    let feature = request.encoding_entry(block)?.1?;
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

/// The token at a token request's cache position `end`.
fn lookahead(request: &Request, end: u32, bos: u32) -> Option<u32> {
    let (mut ids, mut images, range) = (Vec::new(), Vec::new(), end..end.checked_add(1)?);
    let (_, _, cut) = context(request, range, bos, &mut ids, &mut Vec::new(), &mut images)?;
    if cut || !images.is_empty() {
        return None;
    }
    u32::try_from(*ids.first()?).ok()
}

/// The row of a token request's image encoding on slot `slot`.
fn image_row(
    request: &Request,
    input: &GenerationRequest,
    phase: Phase,
    slot: u32,
) -> Option<MediaRow> {
    let block = request.num_encoded_inputs() as usize;
    let (image, encoder) = input
        .multimodal_inputs
        .images
        .iter()
        .flat_map(|image| image.encoders.iter().map(move |encoder| (image, encoder)))
        .nth(block)?;
    let encodes = match encoder.encoder {
        ImageEncoder::Vision => Phase::VisionEncode,
        ImageEncoder::Latent => Phase::LatentEncode,
    };
    if phase != encodes {
        return None;
    }
    let output = u32::try_from(block).ok()?;

    Some(MediaRow {
        request: request.id(),
        slot,
        conditioning: Vec::new(),
        media: Vec::new(),
        step: 0,
        steps: 0,
        seed: 0,
        width: 0,
        height: 0,
        frames: 0,
        rounds: 0,
        unit: 0,
        rank: None,
        image: Some(Arc::from(image.encoded.as_slice())),
        results: vec![output],
        reads: 0,
    })
}

/// Appends a text encoding's prompt to `columns`.
fn push_prompt(columns: &mut Columns, prompt: &[u32]) -> Option<()> {
    let ids = prompt
        .iter()
        .map(|token| i32::try_from(*token).ok())
        .collect::<Option<Vec<_>>>()?;
    let length = i32::try_from(prompt.len()).ok()?;
    let end = i32::try_from(columns.input_ids.len() + prompt.len()).ok()?;

    if columns.rows.query_offsets.is_empty() {
        columns.rows.query_offsets.push(0);
    }
    columns.input_ids.extend(ids);
    columns.rows.positions.extend(0..length);
    columns.rows.seq_lens.push(length);
    columns.rows.query_offsets.push(end);
    columns.rows.logits_rows.push(end - 1);
    Some(())
}

/// Whether a token request's context ends with an image block.
fn ends_with_image(input: &GenerationRequest) -> bool {
    input.generated_token_ids.is_empty()
        && input
            .multimodal_inputs
            .images
            .last()
            .is_some_and(|image| image.position as usize == input.prompt_token_ids.len())
}

/// The sampler's parameter columns of one row.
fn parameters(sampling: &SamplingParams) -> [f32; PARAMETERS] {
    [
        sampling.temperature,
        sampling.top_k as f32,
        sampling.top_p,
        sampling.min_p,
        sampling.repetition_penalty,
        sampling.frequency_penalty,
        sampling.presence_penalty,
        0.0,
    ]
}

/// Whether a request's token-count penalties shape its selection.
fn uses_penalties(sampling: &SamplingParams) -> bool {
    sampling.repetition_penalty != 1.0
        || sampling.frequency_penalty != 0.0
        || sampling.presence_penalty != 0.0
}

/// Appends one call's cells to a column-major commit table over `calls` calls.
fn push_commit(table: &mut Vec<i64>, calls: usize, cells: [i64; COMMIT_FIELDS]) {
    for (column, cell) in cells.into_iter().enumerate() {
        table.insert(column * (calls + 1) + calls, cell);
    }
}

/// Appends `values` to an optional column of `before` entries when it is non-absent.
fn put<T: Clone + PartialEq>(column: &mut Vec<T>, before: usize, values: Vec<T>, absent: T) {
    if column.is_empty() && values.iter().all(|value| *value == absent) {
        return;
    }
    column.resize(before, absent);
    column.extend(values);
}

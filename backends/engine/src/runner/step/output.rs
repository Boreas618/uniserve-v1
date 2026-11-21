//! A causal forward's outputs, and the completion of a step assembled from them.
//!
//! ## The outputs of a forward
//!
//! `StepRunner::forward` returns its outputs in one order, of which a bucket's variant and
//! the runner's config select the entries present. `rows` and `tokens` are the bucket's.
//!
//! | Entry | Type and extent | Present |
//! | --- | --- | --- |
//! | the chosen tokens | U32 `[rows]` | always |
//! | their log-probabilities | F32 `[rows]` | always |
//! | their ranks | I32 `[rows]` | always |
//! | each call's logical position after the commit | I32 `[rows]` | always |
//! | each call's sampling position after the commit | I32 `[rows]` | always |
//! | each row's most likely tokens' log-probabilities, then their ids | F32 and U32 `[rows, candidates]` | when the runner reports candidates |
//! | whether each row's candidates formed a distribution | I32 `[rows]` | in a bucket that draws |
//! | each token's target's log-probability, then its rank | F32 and I32 `[tokens]` | in a bucket that scores its prompt |
//! | each token's most likely tokens' log-probabilities, then their ids | F32 and U32 `[tokens, candidates]` | in a bucket that scores its prompt, when the runner reports candidates |
//!
//! The first three and the candidates are indexed by row, the positions by call (a call's
//! entry is its slot's), and the prompt scores by token. The join bucket of an expert union
//! returns no output.
//!
//! A verification bucket returns the entries above up to the validity flags, the rows being
//! its tokens and the calls its verifications, then each verification's agreed length, U32
//! `[verifications]`. The drafter's bucket returns one entry per chained step: the draft each
//! row proposes at that step, U32 `[rows]`. A runner that speculates returns its sampling
//! outputs from the memory it keeps them in, in the same order.
//!
//! ## The completion
//!
//! [`calls_output`] names one [`CallOutput`] per call of the batch, in the batch's order:
//!
//! - a call's tokens are those of the rows it owns whose logits the batch asked for, in row
//!   order, each with its scores; a row the batch asked nothing of contributes nothing, though
//!   the forward chose a token for it;
//! - a call's state is its slot's positions after the commit, and the default for a call that
//!   runs on no slot;
//! - a call that scores its prompt reports, for each of its tokens that names a target, the
//!   target's scores, in token order;
//! - a call one of whose rows could not be sampled (no candidate formed a distribution, or the
//!   greedy choice is no token of the vocabulary) fails alone, as a numerical fault: the other
//!   calls of the batch complete;
//! - a call whose tokens name a cache entry the batch may not write (`columns::slot_mapping`)
//!   wrote nothing and fails alone, as an invariant violation ([`refuse`]): the control plane
//!   scheduled a row outside the entries its owner may write;
//! - a call one of whose rows the device refused, a token it placed on the device naming an entry
//!   whose writable bit is clear (`prepare_inputs`), wrote nothing there and fails alone the
//!   same way ([`deny`]): the device's progress of the slot left the entries its owner may
//!   write.
//!
//! Every forward's last output, after those above, is that refusal of each `prepare_inputs` row,
//! U32 `[rows]`; the landing reads it apart from the step's own outputs.
//!
//! [`verification_output`] names the same for a verification batch: a call's tokens are its
//! accepted prefix, the drafts its acceptance let stand and the sample after them, each with
//! its scores (the forward keeps the tokens it commits, `speculation`). The drafts a call proposes are added by `speculation::propose`.

use super::columns::Refusal;
use super::readback::HostSlice;
use crate::batch::columns::scored;
use crate::batch::{CallOutput, CallStatus, Columns, ErrorCode};
use crate::error::{Error, Result};
use crate::runner::buckets::Bucket;
use crate::runner::performed;
use tensor::DType;

/// A position the device holds as I32, which is never negative.
const fn length(value: i32) -> u32 {
    if value < 0 { 0 } else { value as u32 }
}

/// Entry `index` of a column of positions; zero for an entry the column does not hold, so a
/// call past the column reads no other call's position.
fn position(column: &[i32], index: usize) -> u32 {
    length(column.get(index).copied().unwrap_or(0))
}

/// Parsed typed slice views of one causal forward's outputs, zero-copy when read from pinned
/// readback memory or backed by owned vectors when read from host tensors.
struct OutputSlices<'a> {
    tokens: &'a [u32],
    logprobs: &'a [f32],
    ranks: &'a [i32],
    logical: &'a [i32],
    sampling: &'a [i32],
    top_values: &'a [f32],
    top_ids: &'a [u32],
    valid: Option<&'a [i32]>,
    prompt: Option<(&'a [f32], &'a [i32])>,
    prompt_values: &'a [f32],
    prompt_ids: &'a [u32],
}

fn parse_host_slices<'a>(
    bucket: &Bucket,
    candidates: u32,
    outputs: &'a [HostSlice<'a>],
) -> Result<OutputSlices<'a>> {
    let width = candidates as usize;
    let mut entries = outputs.iter();
    let mut next = || {
        entries.next().ok_or_else(|| {
            Error::Invariant(format!(
                "the forward of bucket {bucket} returned {} outputs, fewer than its variant \
                 states",
                outputs.len()
            ))
        })
    };

    // When a model's `sample` operator selects tokens directly on device (e.g. distributed TP
    // argmax or `packages/mock::Fixed`) without invoking the runner's built-in scorer, the
    // output list omits `[logprobs, ranks]` (and `[top_values, top_ids]` when `width > 0`).
    let is_verify = bucket.is_verify();
    let prompt_len = if bucket.mode.scores {
        2 + if width > 0 { 2 } else { 0 }
    } else {
        0
    };
    let valid_len = usize::from(!bucket.mode.greedy);
    let agreed_len = usize::from(is_verify);
    let unscored_len = 3 + valid_len + prompt_len + agreed_len;
    let unscored = outputs.len() == unscored_len;

    let tokens = next()?.as_slice::<u32>(DType::U32)?;
    let (logprobs, ranks) = if unscored {
        (&[][..], &[][..])
    } else {
        (
            next()?.as_slice::<f32>(DType::F32)?,
            next()?.as_slice::<i32>(DType::I32)?,
        )
    };
    let logical = next()?.as_slice::<i32>(DType::I32)?;
    let sampling = next()?.as_slice::<i32>(DType::I32)?;

    let (top_values, top_ids) = if !unscored && width > 0 {
        (
            next()?.as_slice::<f32>(DType::F32)?,
            next()?.as_slice::<u32>(DType::U32)?,
        )
    } else {
        (&[][..], &[][..])
    };
    let valid = if bucket.mode.greedy {
        None
    } else {
        Some(next()?.as_slice::<i32>(DType::I32)?)
    };

    let prompt = if bucket.mode.scores {
        Some((
            next()?.as_slice::<f32>(DType::F32)?,
            next()?.as_slice::<i32>(DType::I32)?,
        ))
    } else {
        None
    };
    let (prompt_values, prompt_ids) = if prompt.is_some() && width > 0 {
        (
            next()?.as_slice::<f32>(DType::F32)?,
            next()?.as_slice::<u32>(DType::U32)?,
        )
    } else {
        (&[][..], &[][..])
    };

    Ok(OutputSlices {
        tokens,
        logprobs,
        ranks,
        logical,
        sampling,
        top_values,
        top_ids,
        valid,
        prompt,
        prompt_values,
        prompt_ids,
    })
}

/// Core completion builder over borrowed typed output slices, running in O(T) via an advancing
/// cursor over `columns.rows.calls` rather than O(T * R) linear scans.
fn calls_output_from_slices(
    columns: &Columns,
    vocabulary: u32,
    candidates: u32,
    slices: &OutputSlices<'_>,
) -> Result<Vec<CallOutput>> {
    let rows = &columns.rows;
    let width = candidates as usize;

    if rows.logits_rows.len() > slices.tokens.len() || rows.calls.len() > slices.logical.len() {
        return Err(Error::Invariant(format!(
            "the bucket chose {} tokens and the batch holds {} rows in {} calls",
            slices.tokens.len(),
            rows.logits_rows.len(),
            rows.calls.len()
        )));
    }

    let mut output: Vec<CallOutput> = Vec::with_capacity(rows.calls.len());
    for (index, call) in rows.calls.iter().enumerate() {
        let mut entry = performed();
        let slot = columns.slots.get(call.rows.start as usize);
        if slot.is_some_and(|slot| *slot > 0) {
            entry.step_index = position(slices.sampling, index);
            entry.cache_computed_len = position(slices.logical, index);
            entry.cache_visible_len = position(slices.sampling, index);
        }
        output.push(entry);
    }

    let candidates_of = |values: &[f32], ids: &[u32], index: usize| {
        if width == 0 {
            return (Vec::new(), Vec::new());
        }
        let span = index * width..(index + 1) * width;
        (
            values.get(span.clone()).unwrap_or_default().to_vec(),
            ids.get(span).unwrap_or_default().to_vec(),
        )
    };

    // Advance a single cursor across `rows.calls` in O(1) amortized time per row, falling back
    // to a scan only if call row ranges are non-monotone.
    let mut owner_cursor = 0_usize;
    let calls = &rows.calls;
    for (row, logits_row) in rows.logits_rows.iter().copied().enumerate() {
        let Ok(logits_row) = u32::try_from(logits_row) else {
            continue;
        };
        let row_u32 = row as u32;
        while owner_cursor < calls.len() && calls[owner_cursor].rows.end <= row_u32 {
            owner_cursor += 1;
        }
        let owner = if owner_cursor < calls.len() && calls[owner_cursor].rows.contains(&row_u32) {
            owner_cursor
        } else {
            calls
                .iter()
                .position(|call| call.rows.contains(&row_u32))
                .ok_or_else(|| {
                    Error::Invariant(format!("no call of the batch owns sampling row {row}"))
                })?
        };

        // Fast path: almost always `logits_row` lies within `calls[owner].rows` (including 100%
        // of decode and verification rows).
        if !calls[owner].rows.contains(&logits_row)
            && !calls.iter().any(|call| call.rows.contains(&logits_row))
        {
            return Err(Error::Invariant(format!(
                "sampling row {logits_row} names a row the batch does not hold"
            )));
        }

        let entry = &mut output[owner];
        let token = slices.tokens[row];
        let drawable = slices
            .valid
            .is_none_or(|valid| valid.get(row).is_some_and(|flag| *flag != 0));
        let sampled = token < vocabulary && drawable;
        if !sampled {
            entry.status = CallStatus::Error;
            entry.error_code = Some(ErrorCode::NumericalFault);
            continue;
        }

        let (values, ids) = candidates_of(slices.top_values, slices.top_ids, row);
        entry.tokens.push(token);
        entry.token_logprobs.push(scored(
            token,
            slices.logprobs.get(row).copied().unwrap_or(0.0),
            position(slices.ranks, row),
            &values,
            &ids,
            vocabulary,
        ));
    }

    for entry in &mut output {
        if entry.status == CallStatus::Error {
            entry.tokens.clear();
            entry.token_logprobs.clear();
        }
    }

    if let Some((prompt_logprobs, prompt_ranks)) = slices.prompt {
        let offset = |row: u32| {
            rows.query_offsets
                .get(row as usize)
                .map_or(0, |offset| (*offset).max(0) as usize)
        };

        for (call, entry) in rows.calls.iter().zip(&mut output) {
            for token in offset(call.rows.start)..offset(call.rows.end) {
                let Some(target) = columns
                    .targets
                    .get(token)
                    .and_then(|target| u32::try_from(*target).ok())
                else {
                    continue;
                };
                let Some(logprob) = prompt_logprobs.get(token) else {
                    continue;
                };

                let (values, ids) = candidates_of(slices.prompt_values, slices.prompt_ids, token);
                entry.prompt_logprobs.push(scored(
                    target,
                    *logprob,
                    position(prompt_ranks, token),
                    &values,
                    &ids,
                    vocabulary,
                ));
            }
        }
    }

    Ok(output)
}

/// Zero-copy verification completion over borrowed slices without constructing `token_rows(columns)`.
fn verification_output_from_slices(
    columns: &Columns,
    bucket: &Bucket,
    vocabulary: u32,
    candidates: u32,
    slices: &OutputSlices<'_>,
    agreed: &[u32],
) -> Result<Vec<CallOutput>> {
    let rows = &columns.rows;
    let tokens_total = rows.tokens();
    let width = candidates as usize;

    if tokens_total > slices.tokens.len() || rows.calls.len() > slices.logical.len() {
        return Err(Error::Invariant(format!(
            "the bucket chose {} tokens and the batch holds {} rows in {} calls",
            slices.tokens.len(),
            tokens_total,
            rows.calls.len()
        )));
    }
    if agreed.len() < rows.calls.len() {
        return Err(Error::Invariant(format!(
            "the forward of bucket {bucket} agreed lengths for {} verifications of {}",
            agreed.len(),
            rows.calls.len()
        )));
    }

    let candidates_of = |values: &[f32], ids: &[u32], index: usize| {
        if width == 0 {
            return (Vec::new(), Vec::new());
        }
        let span = index * width..(index + 1) * width;
        (
            values.get(span.clone()).unwrap_or_default().to_vec(),
            ids.get(span).unwrap_or_default().to_vec(),
        )
    };

    let offset = |index: usize| rows.query_offsets.get(index).copied().unwrap_or(0).max(0) as usize;
    let stride_q = (bucket.tokens / bucket.rows.max(1)) as usize;

    let mut output: Vec<CallOutput> = Vec::with_capacity(rows.calls.len());
    for (index, call) in rows.calls.iter().enumerate() {
        let mut entry = performed();
        let row = call.rows.start as usize;
        if columns.slots.get(row).is_some_and(|slot| *slot > 0) {
            entry.step_index = position(slices.sampling, index);
            entry.cache_computed_len = position(slices.logical, index);
            entry.cache_visible_len = position(slices.sampling, index);
        }

        let first = offset(row);
        let last = offset(row + 1).min(tokens_total);
        let real_len = last.saturating_sub(first).min(stride_q);
        let slot_base = index * stride_q;
        // A verification of `real_len` tokens holds `real_len - 1` drafts, so it accepts at most
        // `real_len` tokens. A longer agreed length is no acceptance of this row: the device
        // commit advanced the slot past the tokens it verified, so the call fails as an
        // invariant violation rather than completing with the tokens the row holds.
        let accepted = (agreed[index] as usize).saturating_add(1);
        if accepted > real_len {
            tracing::error!(
                call = index,
                agreed = agreed[index],
                tokens = real_len,
                "a verification agreed past the drafts its row holds"
            );
            output.push(CallOutput {
                status: CallStatus::Error,
                error_code: Some(ErrorCode::InvariantViolation),
                ..performed()
            });
            continue;
        }

        // Check every token of the verification for sampling faults (matching `calls_output`
        // semantics where a fault on any token fails the call) while collecting only the accepted
        // prefix (`agreed + 1` tokens).
        entry.tokens.reserve(accepted.min(real_len));
        entry.token_logprobs.reserve(accepted.min(real_len));

        for ahead in 0..real_len {
            let token_idx = slot_base + ahead;
            let token = slices.tokens[token_idx];
            let drawable = slices
                .valid
                .is_none_or(|valid| valid.get(token_idx).is_some_and(|flag| *flag != 0));
            if token >= vocabulary || !drawable {
                entry.status = CallStatus::Error;
                entry.error_code = Some(ErrorCode::NumericalFault);
                entry.tokens.clear();
                entry.token_logprobs.clear();
                break;
            }
            if ahead < accepted {
                let (values, ids) = candidates_of(slices.top_values, slices.top_ids, token_idx);
                entry.tokens.push(token);
                entry.token_logprobs.push(scored(
                    token,
                    slices.logprobs.get(token_idx).copied().unwrap_or(0.0),
                    position(slices.ranks, token_idx),
                    &values,
                    &ids,
                    vocabulary,
                ));
            }
        }
        output.push(entry);
    }

    Ok(output)
}

/// Zero-copy completion over pinned readback slices for a non-verification step.
pub(crate) fn calls_output_slices(
    columns: &Columns,
    bucket: &Bucket,
    vocabulary: u32,
    candidates: u32,
    outputs: &[HostSlice<'_>],
) -> Result<Vec<CallOutput>> {
    let slices = parse_host_slices(bucket, candidates, outputs)?;
    calls_output_from_slices(columns, vocabulary, candidates, &slices)
}

/// Zero-copy completion over pinned readback slices for a verification step.
pub(crate) fn verification_output_slices(
    columns: &Columns,
    bucket: &Bucket,
    vocabulary: u32,
    candidates: u32,
    outputs: &[HostSlice<'_>],
) -> Result<Vec<CallOutput>> {
    let slices = parse_host_slices(bucket, candidates, outputs)?;
    let agreed = match outputs.last() {
        Some(agreed) => agreed.as_slice::<u32>(DType::U32)?,
        None => &[],
    };
    verification_output_from_slices(columns, bucket, vocabulary, candidates, &slices, agreed)
}

/// Attaches the `[rows, drafts]` proposal tensor read back from a speculative forward to each
/// call's [`CallOutput::draft_token_ids`].
pub(crate) fn attach_proposals(
    columns: &Columns,
    vocabulary: u32,
    drafts: usize,
    proposals: &[u32],
    calls: &mut [CallOutput],
) -> Result<()> {
    if drafts == 0 {
        return Ok(());
    }
    for (call, output) in columns.rows.calls.iter().zip(calls) {
        if output.status != CallStatus::Ok || output.tokens.is_empty() {
            continue;
        }
        let Some(row) = (call.rows.end as usize).checked_sub(1) else {
            continue;
        };
        let base = row * drafts;
        let slice = proposals.get(base..base + drafts).ok_or_else(|| {
            Error::Invariant(format!(
                "proposals hold {} entries and row {row} needs {drafts} drafts",
                proposals.len()
            ))
        })?;
        for &token in slice {
            if token >= vocabulary {
                break;
            }
            output.draft_token_ids.push(token);
        }
    }
    Ok(())
}

/// Fails every call one of whose `prepare_inputs` rows the device refused (`denied[row]` set):
/// a token of the row the device placed named an entry it may not write and wrote nothing, so
/// the call fails as an invariant violation, as one the host refused ([`refuse`]). A
/// verification's `prepare_inputs` rows are its calls, any other step's the batch's rows, which
/// their calls own.
pub(crate) fn deny(calls: &mut [CallOutput], columns: &Columns, verify: bool, denied: &[u32]) {
    for (index, call) in columns.rows.calls.iter().enumerate() {
        let rows = match verify {
            true => index..index + 1,
            false => call.rows.start as usize..call.rows.end as usize,
        };
        let refused = rows
            .into_iter()
            .any(|row| denied.get(row).is_some_and(|flag| *flag != 0));
        if !refused {
            continue;
        }

        tracing::error!(
            call = index,
            slot = call.slot,
            "the device refused a write of a call outside the entries its owner may write"
        );
        if let Some(entry) = calls.get_mut(index) {
            *entry = CallOutput {
                status: CallStatus::Error,
                error_code: Some(ErrorCode::InvariantViolation),
                ..performed()
            };
        }
    }
}

/// Fails each call of `refused`, by its index among `calls` with the reason it was refused
/// (`columns::slot_mapping`): its tokens wrote no cache entry, so it reports no token and no
/// state, as an invariant violation of the control plane, which scheduled a row outside the
/// entries its owner may write. The reason is logged: a failed call states a message only for a
/// refused input.
pub(crate) fn refuse(calls: &mut [CallOutput], refused: &[Refusal]) {
    for (index, reason) in refused {
        tracing::error!(call = index, %reason, "a call writes a cache entry it may not");

        if let Some(entry) = calls.get_mut(*index) {
            *entry = CallOutput {
                status: CallStatus::Error,
                error_code: Some(ErrorCode::InvariantViolation),
                ..performed()
            };
        }
    }
}

#[cfg(test)]
mod tests {
    use std::borrow::Cow;

    use super::*;
    use crate::batch::{Row, Rows};

    /// A call one of whose `prepare_inputs` rows the device refused fails as an invariant
    /// violation, the calls beside it untouched: a decode's rows are the batch's, a verification's
    /// its calls.
    #[test]
    fn a_call_whose_row_the_device_refused_fails() {
        let call = |slot, rows| Row {
            slot,
            function: Cow::Borrowed("decode"),
            cache_group: 0,
            rows,
        };
        let columns = Columns {
            rows: Rows {
                calls: vec![call(1, 0..1), call(2, 1..3)],
                ..Rows::default()
            },
            ..Columns::default()
        };
        let completed = || vec![performed(), performed()];

        let mut calls = completed();
        deny(&mut calls, &columns, false, &[0, 0, 1]);
        assert_eq!(calls[0].status, CallStatus::Ok);
        assert_eq!(calls[1].status, CallStatus::Error);
        assert_eq!(calls[1].error_code, Some(ErrorCode::InvariantViolation));

        // A verification's second `prepare_inputs` row is its second call.
        let mut calls = completed();
        deny(&mut calls, &columns, true, &[0, 1, 0]);
        assert_eq!(calls[0].status, CallStatus::Ok);
        assert_eq!(calls[1].status, CallStatus::Error);

        let mut calls = completed();
        deny(&mut calls, &columns, false, &[0, 0, 0]);
        assert!(calls.iter().all(|call| call.status == CallStatus::Ok));
    }

    /// A verification of one draft stands at most that draft: an agreed length past it (here 5,
    /// with the device's positions advanced by 6) fails the call as an invariant violation,
    /// reporting no token and no position, instead of completing with the tokens the row holds.
    #[test]
    fn an_agreed_length_past_the_rows_drafts_fails_the_call() {
        const DRAFTS: u32 = 1;
        let bucket = Bucket::verify(1, DRAFTS, true);
        let columns = Columns {
            rows: Rows {
                calls: vec![Row {
                    slot: 1,
                    function: Cow::Borrowed("verify"),
                    cache_group: 0,
                    rows: 0..1,
                }],
                positions: vec![10, 11],
                cache_positions: vec![10, 11],
                seq_lens: vec![12],
                query_offsets: vec![0, 2],
                logits_rows: vec![0],
            },
            slots: vec![1],
            ..Columns::default()
        };
        let slices = |logical: &'static [i32]| OutputSlices {
            tokens: &[7, 8],
            logprobs: &[0.0, 0.0],
            ranks: &[1, 1],
            logical,
            sampling: logical,
            top_values: &[],
            top_ids: &[],
            valid: None,
            prompt: None,
            prompt_values: &[],
            prompt_ids: &[],
        };

        let past = slices(&[16]);
        let calls = verification_output_from_slices(&columns, &bucket, 32, 0, &past, &[5]).unwrap();
        assert_eq!(calls[0].status, CallStatus::Error);
        assert_eq!(calls[0].error_code, Some(ErrorCode::InvariantViolation));
        assert!(calls[0].tokens.is_empty());
        assert_eq!(calls[0].cache_computed_len, 0);

        // The draft standing is the most the row accepts.
        let stood = slices(&[12]);
        let calls = verification_output_from_slices(&columns, &bucket, 32, 0, &stood, &[1]).unwrap();
        assert_eq!(calls[0].status, CallStatus::Ok);
        assert_eq!(calls[0].tokens, [7, 8]);
        assert_eq!(calls[0].cache_computed_len, 12);
    }
}

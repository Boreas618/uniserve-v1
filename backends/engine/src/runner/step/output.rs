//! A causal forward's outputs, and the completion of a step assembled from them.
//!
//! ## The outputs of a forward
//!
//! `StepRunner::forward` returns its outputs in one order, of which a bucket's variant and
//! the runner's config select the entries present. `rows` and `tokens` are the bucket's, and
//! `logits` its logits rows (`Bucket::logits`: a strided bucket's every token, a packed bucket's
//! rows).
//!
//! | Entry | Type and extent | Present |
//! | --- | --- | --- |
//! | the chosen tokens: the token the function chose after each logits row's position | U32 `[logits]` | always |
//! | their log-probabilities, then their ranks | F32 and I32 `[logits]` | in a bucket that draws |
//! | each logits row's most likely tokens' log-probabilities, then their ids | F32 and U32 `[logits, candidates]` | in a bucket that draws, when the runner reports candidates |
//! | whether each logits row's candidates formed a distribution | I32 `[logits]` | in a bucket that draws |
//! | each token's target's log-probability, then its rank | F32 and I32 `[tokens]` | in a bucket that scores its prompt |
//! | each token's most likely tokens' log-probabilities, then their ids | F32 and U32 `[tokens, candidates]` | in a bucket that scores its prompt, when the runner reports candidates |
//! | the positions each row committed, `u32::MAX` for a row error (`evoserve::progress::Commit`) | U32 `[rows]` | always |
//! | whether each logits row's position stands (`evoserve::model::Outputs::commit`, every one where the function states none) | U32 `[logits]` | always |
//! | each row's write refusal (`prepare_inputs`) | U32 `[rows]` | always |
//!
//! The join bucket of an expert union returns no output.
//!
//! ## The completion
//!
//! [`calls_output`] names one [`CallOutput`] per call of the batch, in the batch's order:
//!
//! - a staged call's tokens are those of the rows it owns whose logits the batch asked for, in
//!   row order, each with its scores; a row the batch asked nothing of contributes nothing,
//!   though the forward chose a token for it;
//! - a strided call's tokens are the tokens its row's standing logits rows chose, in order, as
//!   many as the commit states its row committed, each with its scores;
//! - a call's committed positions are the commit's for its rows;
//! - a call that scores its prompt reports, for each of its tokens that names a target, the
//!   target's scores, in token order;
//! - a call one of whose logits rows could not be sampled (no candidate formed a distribution,
//!   or the choice is no token of the vocabulary) fails alone, as a numerical fault: the other
//!   calls of the batch complete;
//! - a call whose row the commit refused otherwise (its standing positions are no path of its
//!   tree, or more than its tokens) fails alone, as an invariant violation: its function stated
//!   a commit the base cannot apply;
//! - a call whose tokens name a cache entry the batch may not write (`columns::slot_mapping`)
//!   wrote nothing and fails alone, as an invariant violation ([`refuse`]): the control plane
//!   scheduled a row outside the entries its owner may write;
//! - a call one of whose rows the device refused, a token it placed on the device naming an entry
//!   whose writable bit is clear (`prepare_inputs`), wrote nothing there and fails alone the
//!   same way ([`deny`]): the device's progress of the slot left the entries its owner may
//!   write.

use super::columns::Refusal;
use super::readback::HostSlice;
use crate::batch::columns::scored;
use crate::batch::{CallOutput, CallStatus, Columns, ErrorCode};
use crate::error::{Error, Result};
use crate::runner::buckets::Bucket;
use crate::runner::performed;
use tensor::DType;

/// The positions a row committed when the commit refused it (`evoserve::progress::Commit`).
const ROW_ERROR: u32 = u32::MAX;

/// A position the device holds as I32, which is never negative.
const fn length(value: i32) -> u32 {
    if value < 0 { 0 } else { value as u32 }
}

/// Entry `index` of a column of positions; zero for an entry the column does not hold.
fn position(column: &[i32], index: usize) -> u32 {
    length(column.get(index).copied().unwrap_or(0))
}

/// Typed views of one causal forward's outputs (module documentation), zero-copy over the
/// page-locked memory they were read back into.
pub(crate) struct Read<'a> {
    tokens: &'a [u32],
    logprobs: &'a [f32],
    ranks: &'a [i32],
    top_values: &'a [f32],
    top_ids: &'a [u32],
    valid: Option<&'a [i32]>,
    prompt: Option<(&'a [f32], &'a [i32])>,
    prompt_values: &'a [f32],
    prompt_ids: &'a [u32],
    committed: &'a [u32],
    stands: &'a [u32],
    /// Each row's write refusal.
    pub(crate) refused: &'a [u32],
}

/// The outputs of a forward of `bucket` for a runner that reports `candidates` candidates a
/// scored row, as [`Read`] views them.
///
/// # Errors
///
/// [`Error::Invariant`] for fewer outputs than the bucket's variant states, or one of another
/// element type.
pub(crate) fn read<'a>(
    bucket: &Bucket,
    candidates: u32,
    outputs: &'a [HostSlice<'a>],
) -> Result<Read<'a>> {
    let short = || {
        Error::Invariant(format!(
            "the forward of bucket {bucket} returned {} outputs, fewer than its variant states",
            outputs.len()
        ))
    };
    let split = outputs.len().checked_sub(3).ok_or_else(short)?;
    let (stated, tail) = outputs.split_at(split);
    let mut entries = stated.iter();
    let mut next = || entries.next().ok_or_else(short);

    // A bucket that draws scores its chosen tokens and states their validity.
    let drawn = !bucket.mode.greedy;
    let tokens = next()?.as_slice::<u32>(DType::U32)?;
    let (logprobs, ranks) = match drawn {
        true => (
            next()?.as_slice::<f32>(DType::F32)?,
            next()?.as_slice::<i32>(DType::I32)?,
        ),
        false => (&[][..], &[][..]),
    };
    let (top_values, top_ids) = match drawn && candidates > 0 {
        true => (
            next()?.as_slice::<f32>(DType::F32)?,
            next()?.as_slice::<u32>(DType::U32)?,
        ),
        false => (&[][..], &[][..]),
    };
    let valid = match drawn {
        true => Some(next()?.as_slice::<i32>(DType::I32)?),
        false => None,
    };

    let prompt = match bucket.mode.scores {
        true => Some((
            next()?.as_slice::<f32>(DType::F32)?,
            next()?.as_slice::<i32>(DType::I32)?,
        )),
        false => None,
    };
    let (prompt_values, prompt_ids) = match prompt.is_some() && candidates > 0 {
        true => (
            next()?.as_slice::<f32>(DType::F32)?,
            next()?.as_slice::<u32>(DType::U32)?,
        ),
        false => (&[][..], &[][..]),
    };

    Ok(Read {
        tokens,
        logprobs,
        ranks,
        top_values,
        top_ids,
        valid,
        prompt,
        prompt_values,
        prompt_ids,
        committed: tail[0].as_slice::<u32>(DType::U32)?,
        stands: tail[1].as_slice::<u32>(DType::U32)?,
        refused: tail[2].as_slice::<u32>(DType::U32)?,
    })
}

/// One [`CallOutput`] per call of `columns`, a batch a step of `bucket` served, from the step's
/// outputs `read` (module documentation, the completion).
///
/// # Errors
///
/// [`Error::Invariant`] for outputs of fewer rows or logits rows than the batch holds.
pub(crate) fn calls_output(
    columns: &Columns,
    bucket: &Bucket,
    vocabulary: u32,
    candidates: u32,
    read: &Read<'_>,
) -> Result<Vec<CallOutput>> {
    let rows = &columns.rows;
    let width = candidates as usize;
    let stride = bucket.stride() as usize;
    let logits = match stride {
        0 => rows.rows(),
        _ => rows.rows() * stride,
    };
    if read.tokens.len() < logits
        || read.stands.len() < logits
        || read.committed.len() < rows.rows()
    {
        return Err(Error::Invariant(format!(
            "the bucket chose {} tokens and committed {} rows, and the batch holds {} rows and \
             {logits} logits rows",
            read.tokens.len(),
            read.committed.len(),
            rows.rows()
        )));
    }

    // The scores of the token logits row `logit` chose.
    let scores = |token: u32, logit: usize| {
        let (values, ids) = match width {
            0 => (&[][..], &[][..]),
            _ => {
                let span = logit * width..(logit + 1) * width;
                (
                    read.top_values.get(span.clone()).unwrap_or_default(),
                    read.top_ids.get(span).unwrap_or_default(),
                )
            }
        };
        scored(
            token,
            read.logprobs.get(logit).copied().unwrap_or(0.0),
            position(read.ranks, logit),
            values,
            ids,
            vocabulary,
        )
    };
    // Whether logits row `logit` chose a token of the vocabulary from a distribution.
    let sampled = |logit: usize| {
        let drawable = read
            .valid
            .is_none_or(|valid| valid.get(logit).is_some_and(|flag| *flag != 0));
        read.tokens[logit] < vocabulary && drawable
    };
    let failed = |code: ErrorCode| CallOutput {
        status: CallStatus::Error,
        error_code: Some(code),
        ..performed()
    };

    let mut output = Vec::with_capacity(rows.calls.len());
    for call in &rows.calls {
        let owned = call.rows.start as usize..call.rows.end as usize;
        let mut entry = performed();

        // The logits rows of the call's rows: a staged row's own when it samples, a strided
        // row's every token.
        let mut chosen = Vec::new();
        for row in owned.clone() {
            match stride {
                0 => {
                    if rows.logits_rows.get(row).is_some_and(|held| *held >= 0) {
                        chosen.push((row, row));
                    }
                }
                _ => {
                    let count = rows
                        .query_offsets
                        .get(row..row + 2)
                        .map_or(0, |span| usize::try_from(span[1] - span[0]).unwrap_or(0));
                    chosen.extend((0..count.min(stride)).map(|t| (row, row * stride + t)));
                }
            }
        }
        if chosen.iter().any(|&(_, logit)| !sampled(logit)) {
            output.push(failed(ErrorCode::NumericalFault));
            continue;
        }

        // What the commit made of the call's rows: a row error with every token sampled is a
        // statement of the function's the base could not apply.
        let committed: Vec<u32> = owned.clone().map(|row| read.committed[row]).collect();
        let held = |row: usize| chosen.iter().filter(|(of, _)| *of == row).count();
        let beyond = owned
            .clone()
            .zip(&committed)
            .any(|(row, &count)| count != ROW_ERROR && stride > 0 && count as usize > held(row));
        if committed.contains(&ROW_ERROR) || beyond {
            tracing::error!(
                slot = call.slot,
                ?committed,
                "the commit refused a row of the call: its standing positions are no path of \
                 its tokens"
            );
            output.push(failed(ErrorCode::InvariantViolation));
            continue;
        }
        entry.committed = committed.iter().sum();

        // A staged row's choice is its committed token; a strided row's committed tokens are its
        // standing logits rows' choices, in order, as many as it committed.
        for row in owned {
            let of_row = chosen
                .iter()
                .filter(|(of, _)| *of == row)
                .map(|(_, logit)| *logit);
            let standing: Vec<usize> = match stride {
                0 => of_row.collect(),
                _ => of_row
                    .filter(|&logit| read.stands[logit] != 0)
                    .take(read.committed[row] as usize)
                    .collect(),
            };
            for logit in standing {
                let token = read.tokens[logit];
                entry.tokens.push(token);
                entry.token_logprobs.push(scores(token, logit));
            }
        }
        output.push(entry);
    }

    if let Some((prompt_logprobs, prompt_ranks)) = read.prompt {
        let offset = |row: u32| {
            rows.query_offsets
                .get(row as usize)
                .map_or(0, |offset| (*offset).max(0) as usize)
        };

        for (call, entry) in rows.calls.iter().zip(&mut output) {
            if entry.status == CallStatus::Error {
                continue;
            }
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

                let (values, ids) = match width {
                    0 => (&[][..], &[][..]),
                    _ => {
                        let span = token * width..(token + 1) * width;
                        (
                            read.prompt_values.get(span.clone()).unwrap_or_default(),
                            read.prompt_ids.get(span).unwrap_or_default(),
                        )
                    }
                };
                entry.prompt_logprobs.push(scored(
                    target,
                    *logprob,
                    position(prompt_ranks, token),
                    values,
                    ids,
                    vocabulary,
                ));
            }
        }
    }

    Ok(output)
}

/// The bit of a `prepare_inputs` row's refusals (`evoserve::progress::PrepareArgs::refused`)
/// for a token the device placed that names an entry it may not write.
pub(crate) const DENIED: u32 = 1;

/// The bit of a `prepare_inputs` row's refusals for an entry that names a page past the arena's
/// held extent (`crate::memory::pool::Extent`).
pub(crate) const BEYOND: u32 = 2;

/// What a call one of whose entries names a page past the arena's held extent is failed with.
pub(crate) const PAST_EXTENT: &str = "a page table entry names a page past the arena's held extent";

/// Fails every call one of whose `prepare_inputs` rows the device refused (`denied[row]`
/// nonzero), as an invariant violation, as one the host refused ([`refuse`]):
///
/// - [`BEYOND`]: an entry of the row's tables names a page whose bytes reach past the extent of
///   the arena the step was staged with, which took no slot or page; the call states
///   [`PAST_EXTENT`];
/// - [`DENIED`]: a token of the row the device placed named an entry it may not write, and wrote
///   nothing.
///
/// A step's `prepare_inputs` rows are the batch's rows, which their calls own.
pub(crate) fn deny(calls: &mut [CallOutput], columns: &Columns, denied: &[u32]) {
    for (index, call) in columns.rows.calls.iter().enumerate() {
        let rows = call.rows.start as usize..call.rows.end as usize;
        let refused = rows
            .into_iter()
            .filter_map(|row| denied.get(row))
            .fold(0, |bits, flag| bits | flag);
        if refused == 0 {
            continue;
        }

        let message = if refused & BEYOND != 0 {
            tracing::error!(call = index, slot = call.slot, "{PAST_EXTENT}");
            Some(PAST_EXTENT.to_owned())
        } else if refused & DENIED != 0 {
            tracing::error!(
                call = index,
                slot = call.slot,
                "the device refused a write of a call outside the entries its owner may write"
            );
            None
        } else {
            // A bit the kernel does not state: the call fails all the same.
            tracing::error!(
                call = index,
                slot = call.slot,
                refused,
                "the device refused a call's row for a reason the base does not know"
            );
            None
        };
        if let Some(entry) = calls.get_mut(index) {
            *entry = CallOutput {
                status: CallStatus::Error,
                error_code: Some(ErrorCode::InvariantViolation),
                error_message: message,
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

    /// The columns of calls on slots `1..` whose rows hold `counts` tokens, each sampling.
    fn calls(function: &'static str, counts: &[i32]) -> Columns {
        let mut offsets = vec![0];
        for count in counts {
            offsets.push(offsets.last().unwrap() + count);
        }
        let tokens = *offsets.last().unwrap() as usize;
        Columns {
            rows: Rows {
                calls: (0..counts.len() as u32)
                    .map(|row| Row {
                        slot: row + 1,
                        function: Cow::Borrowed(function),
                        cache_group: 0,
                        rows: row..row + 1,
                    })
                    .collect(),
                positions: vec![0; tokens],
                cache_positions: vec![0; tokens],
                seq_lens: counts.to_vec(),
                query_offsets: offsets,
                logits_rows: (0..counts.len() as i32).collect(),
            },
            slots: (1..=counts.len() as i32).collect(),
            ..Columns::default()
        }
    }

    /// Outputs of a greedy step: its chosen tokens, committed positions and standing flags.
    fn outputs<'a>(tokens: &'a [u32], committed: &'a [u32], stands: &'a [u32]) -> Read<'a> {
        Read {
            tokens,
            logprobs: &[],
            ranks: &[],
            top_values: &[],
            top_ids: &[],
            valid: None,
            prompt: None,
            prompt_values: &[],
            prompt_ids: &[],
            committed,
            stands,
            refused: &[],
        }
    }

    /// A call one of whose `prepare_inputs` rows the device refused fails as an invariant
    /// violation, the calls beside it untouched.
    #[test]
    fn a_call_whose_row_the_device_refused_fails() {
        let mut columns = calls("decode", &[1, 1, 1]);
        columns.rows.calls = vec![
            columns.rows.calls[0].clone(),
            Row {
                rows: 1..3,
                ..columns.rows.calls[1].clone()
            },
        ];
        let completed = || vec![performed(), performed()];

        let mut calls = completed();
        deny(&mut calls, &columns, &[0, 0, DENIED]);
        assert_eq!(calls[0].status, CallStatus::Ok);
        assert_eq!(calls[1].status, CallStatus::Error);
        assert_eq!(calls[1].error_code, Some(ErrorCode::InvariantViolation));
        assert_eq!(calls[1].error_message, None);

        // A row whose entry names a page past the arena's extent fails its call by name, whatever
        // else the row was refused.
        for refused in [BEYOND, BEYOND | DENIED] {
            let mut calls = completed();
            deny(&mut calls, &columns, &[refused, 0, 0]);
            assert_eq!(calls[0].status, CallStatus::Error);
            assert_eq!(calls[0].error_code, Some(ErrorCode::InvariantViolation));
            assert_eq!(calls[0].error_message.as_deref(), Some(PAST_EXTENT));
            assert_eq!(calls[1].status, CallStatus::Ok);
        }

        let mut calls = completed();
        deny(&mut calls, &columns, &[0, 0, 0]);
        assert!(calls.iter().all(|call| call.status == CallStatus::Ok));
    }

    /// A strided row's committed tokens are the choices of its standing logits rows, in order,
    /// as many as the commit states it committed: a chain's prefix, a tree's path past a
    /// rejected sibling, the token chosen after the last one included.
    #[test]
    fn a_strided_rows_tokens_are_its_standing_positions_choices() {
        let bucket = Bucket::strided("chain", 2, 4, true);
        let columns = calls("chain", &[4, 3]);
        let tokens = [10, 11, 12, 13, 20, 21, 22, 0];
        // Row 0 stands 0 and 1; row 1 stands 0 and 2, its token 1 a rejected sibling.
        let stands = [1, 1, 0, 0, 1, 0, 1, 0];
        let read = outputs(&tokens, &[2, 2], &stands);

        let calls = calls_output(&columns, &bucket, 32, 0, &read).unwrap();
        assert_eq!(calls[0].tokens, [10, 11]);
        assert_eq!(calls[1].tokens, [20, 22]);
        assert_eq!((calls[0].committed, calls[1].committed), (2, 2));
    }

    /// A row the commit refused, or one that commits more positions than it holds, fails as an
    /// invariant violation, reporting no token; a token past the vocabulary is a numerical
    /// fault. The calls beside it complete.
    #[test]
    fn a_row_the_commit_refused_fails_its_call() {
        let bucket = Bucket::strided("chain", 2, 2, true);
        let columns = calls("chain", &[2, 1]);
        let stands = [1, 1, 1, 0];

        for (committed, tokens, code) in [
            ([ROW_ERROR, 1], [5, 6, 7, 0], ErrorCode::InvariantViolation),
            ([1, 2], [5, 6, 7, 0], ErrorCode::InvariantViolation),
            ([2, 1], [5, 99, 7, 0], ErrorCode::NumericalFault),
        ] {
            let read = outputs(&tokens, &committed, &stands);
            let calls = calls_output(&columns, &bucket, 32, 0, &read).unwrap();
            let (failed, served) = match code {
                ErrorCode::NumericalFault => (0, 1),
                _ if committed[0] == ROW_ERROR => (0, 1),
                _ => (1, 0),
            };
            assert_eq!(calls[failed].status, CallStatus::Error, "{committed:?}");
            assert_eq!(calls[failed].error_code, Some(code));
            assert!(calls[failed].tokens.is_empty());
            assert_eq!(calls[served].status, CallStatus::Ok);
        }
    }

    /// A staged call's token is its row's choice, and it commits its row's tokens.
    #[test]
    fn a_staged_call_reports_its_choice_and_its_tokens_committed() {
        let bucket = Bucket::prefill(2, 8, crate::batch::StepMode::PREFILL_GREEDY);
        let mut columns = calls("prefill", &[3, 2]);
        columns.rows.logits_rows = vec![-1, 1];
        let read = outputs(&[4, 9], &[3, 2], &[1, 1]);

        let calls = calls_output(&columns, &bucket, 32, 0, &read).unwrap();
        assert!(calls[0].tokens.is_empty());
        assert_eq!(calls[1].tokens, [9]);
        assert_eq!((calls[0].committed, calls[1].committed), (3, 2));
    }
}

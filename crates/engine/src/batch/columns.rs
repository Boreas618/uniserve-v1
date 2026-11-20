//! Host-side batch column encoders and row packers (`specs/core.md` C4).
//!
//! Pure host functions that pack request sampling parameters, counter-based Philox uniform draws,
//! logit adjustment flags/ban masks, per-slot initial count/bias rows, device commit tables, and
//! scored logprob outputs. Device token selection (`sample`) and draft acceptance (`accept`) are
//! operators registered in the package registry (`packages/builtin-kernels`, `packages/mock`,
//! `packages/accept`), never a hardcoded engine sampler.

use nn::NO_SLOT;
use ops::sampler::ban_words;
use proto::module::commit::{COMMIT_FIELDS, column};
use proto::module::sampler::{PARAMETER_COLUMNS, TEMPERATURE, TOP_K};

use crate::batch::philox::DrawAddress;
use crate::error::{Error, Result};

/// Builds a slot's initial token count row (`[vocabulary]` I32) from `history`.
///
/// # Errors
///
/// [`Error::Invalid`] when `slot >= slots`.
pub(crate) fn count_row(
    slots: u32,
    vocabulary: u32,
    slot: u32,
    history: &[u32],
) -> Result<Vec<i32>> {
    if slot >= slots {
        return Err(Error::Invalid(format!(
            "a new slot names slot {slot} of tables of {slots} slots"
        )));
    }
    let mut row = vec![0_i32; vocabulary as usize];
    for &token in history {
        if let Some(count) = row.get_mut(token as usize) {
            *count += 1;
        }
    }
    Ok(row)
}

/// Builds a slot's additive logit bias row (`[vocabulary]` FP32) from `bias` and optional
/// `allowed` token whitelist (`-inf` outside `allowed`, taking precedence over `bias`).
///
/// # Errors
///
/// [`Error::Invalid`] when `slot >= slots`.
pub(crate) fn bias_row(
    slots: u32,
    vocabulary: u32,
    slot: u32,
    bias: &[(u32, f32)],
    allowed: Option<&[u32]>,
) -> Result<Vec<f32>> {
    if slot >= slots {
        return Err(Error::Invalid(format!(
            "a bias row names slot {slot} of tables of {slots} slots"
        )));
    }
    let vocabulary = vocabulary as usize;
    let mut row = match allowed {
        Some(allowed) => {
            let mut row = vec![f32::NEG_INFINITY; vocabulary];
            for &token in allowed {
                if let Some(entry) = row.get_mut(token as usize) {
                    *entry = 0.0;
                }
            }
            row
        }
        None => vec![0.0; vocabulary],
    };

    for &(token, bias) in bias {
        if let Some(entry) = row.get_mut(token as usize)
            && *entry != f32::NEG_INFINITY
        {
            *entry = bias;
        }
    }
    Ok(row)
}

/// Writes the parameter column of a bucket (`[bucket_rows, PARAMETER_COLUMNS]` FP32, row-major)
/// directly into `encoded` from `columns`. Greedy rows (`temperature == 0.0`) receive `top_k = 1.0`
/// so a mixed drawing batch still selects their single largest shaped logit.
///
/// # Errors
///
/// [`Error::Invalid`] when `columns` is not whole rows or exceeds `encoded`.
pub(crate) fn write_parameters(columns: &[f32], encoded: &mut [f32]) -> Result<()> {
    let width = PARAMETER_COLUMNS as usize;
    let bucket_rows = encoded.len() / width;
    if !columns.len().is_multiple_of(width) || columns.len() > encoded.len() {
        return Err(Error::Invalid(format!(
            "{} sampling parameters for a bucket of {bucket_rows} rows of {width}",
            columns.len()
        )));
    }

    encoded[..columns.len()].copy_from_slice(columns);
    encoded[columns.len()..].fill(0.0);
    for row in encoded[..columns.len()].chunks_exact_mut(width) {
        if row[TEMPERATURE as usize] == 0.0 {
            row[TOP_K as usize] = 1.0;
        }
    }
    Ok(())
}

/// Writes the uniform draw column directly into `encoded` (`[bucket_rows]` FP32).
///
/// # Errors
///
/// [`Error::Invalid`] when `addresses` exceeds `encoded.len()`.
pub(crate) fn write_draws(addresses: &[DrawAddress], encoded: &mut [f32]) -> Result<()> {
    let bucket_rows = encoded.len();
    if addresses.len() > bucket_rows {
        return Err(Error::Invalid(format!(
            "{} draw addresses for a bucket of {bucket_rows} rows",
            addresses.len()
        )));
    }

    for (draw, address) in encoded[..addresses.len()].iter_mut().zip(addresses) {
        *draw = address.uniform();
    }
    encoded[addresses.len()..].fill(0.0);
    Ok(())
}

/// Writes adjustment flags/mask indices into `rows` (`[bucket_rows, 2]` U32) and returns packed
/// ban bitmasks (`[masks, ceil(vocabulary / 32)]` U32).
///
/// # Errors
///
/// [`Error::Invalid`] when `biased` or `banned` exceeds `bucket_rows`.
pub(crate) fn write_adjustments(
    biased: &[bool],
    banned: &[Vec<u32>],
    vocabulary: u32,
    rows: &mut [u32],
) -> Result<Vec<u32>> {
    let bucket_rows = rows.len() / 2;
    if biased.len() > bucket_rows || banned.len() > bucket_rows {
        return Err(Error::Invalid(format!(
            "adjustments of {} flagged and {} banning rows for a bucket of {bucket_rows} rows",
            biased.len(),
            banned.len()
        )));
    }
    let words = ban_words(vocabulary) as usize;

    let mut masks = Vec::new();
    for row in 0..bucket_rows {
        let flagged = biased.get(row).copied().unwrap_or(false);
        rows[2 * row] = u32::from(flagged);

        let tokens = banned.get(row).map_or(&[][..], Vec::as_slice);
        if tokens.is_empty() {
            rows[2 * row + 1] = NO_SLOT;
            continue;
        }

        let index = masks.len() / words;
        rows[2 * row + 1] = index as u32;
        masks.resize(masks.len() + words, 0_u32);
        let mask = &mut masks[index * words..];
        for &token in tokens.iter().filter(|token| **token < vocabulary) {
            mask[(token / 32) as usize] |= 1 << (token % 32);
        }
    }
    Ok(masks)
}

/// Packs a `[COMMIT_FIELDS, rows]` I64 batch commit table into `[COMMIT_FIELDS, capacity]` I32,
/// filling trailing padding rows with inert `-1` slot/task entries.
///
/// # Errors
///
/// [`Error::Invariant`] on malformed dimensions; [`Error::Invalid`] for values outside `i32`.
pub(crate) fn commit_table(commit: &[i64], rows: usize, capacity: usize) -> Result<Vec<i32>> {
    if commit.len() != COMMIT_FIELDS * rows || rows > capacity {
        return Err(Error::Invariant(format!(
            "a commit table of {} values for {COMMIT_FIELDS} fields of {rows} rows in a table \
             of {capacity}",
            commit.len()
        )));
    }

    let mut table = vec![0_i32; COMMIT_FIELDS * capacity];
    for row in rows..capacity {
        table[column::SLOT * capacity + row] = -1;
        table[column::TASK * capacity + row] = -1;
    }
    for field in 0..COMMIT_FIELDS {
        for row in 0..rows {
            let value = commit[field * rows + row];
            table[field * capacity + row] = i32::try_from(value).map_err(|_| {
                Error::Invalid(format!("a commit table value {value} does not fit i32"))
            })?;
        }
    }
    Ok(table)
}

/// Returns an inert `[COMMIT_FIELDS, rows]` I64 commit table (slot and task `-1`, all other fields
/// zero) for warmup/rehearsal graph captures.
pub(crate) fn inert_commit(rows: usize) -> Vec<i64> {
    let mut table = vec![0_i64; COMMIT_FIELDS * rows];
    for row in 0..rows {
        table[column::SLOT * rows + row] = -1;
        table[column::TASK * rows + row] = -1;
    }
    table
}

/// Assembles one scored token's logprob entries: the chosen token followed by ranked top
/// candidates within `vocabulary`.
pub(crate) fn scored(
    token: u32,
    logprob: f32,
    rank: u32,
    values: &[f32],
    ids: &[u32],
    vocabulary: u32,
) -> Vec<proto::request::TokenLogprob> {
    let mut entries = Vec::with_capacity(1 + values.len());
    entries.push(proto::request::TokenLogprob {
        token_id: token,
        logprob,
        rank,
    });

    for (index, (&value, &id)) in values.iter().zip(ids).enumerate() {
        if id >= vocabulary {
            continue;
        }
        let above = values[..index]
            .iter()
            .filter(|other| **other > value)
            .count();

        entries.push(proto::request::TokenLogprob {
            token_id: id,
            logprob: value,
            rank: above as u32 + 1,
        });
    }
    entries
}

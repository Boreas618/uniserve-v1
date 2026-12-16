//! Host-side batch column encoders and row packers.
//!
//! Pure host functions that pack request sampling parameters, counter-based Philox uniform draws,
//! logit adjustment flags/ban masks, per-slot initial count/bias rows, and scored logprob
//! outputs. Device token selection (`sample`) and acceptance (`accept`) are operators registered
//! in the package registry (`packages/builtin-kernels`, `packages/mock`, `packages/accept`), never
//! a hardcoded engine sampler.

use hlse::sampling::ban_words;
use hlse::sampling::parameters::{PARAMETER_COLUMNS, TEMPERATURE, TOP_K};
use ops::NO_SLOT;

use super::{ValidationError, ValidationResult};

/// Builds a slot's initial token count row (`[vocabulary]` I32) from `history`.
///
/// # Errors
///
/// [`ValidationError`] when `slot >= slots`.
pub(crate) fn count_row(
    slots: u32,
    vocabulary: u32,
    slot: u32,
    history: &[u32],
) -> ValidationResult<Vec<i32>> {
    if slot >= slots {
        return Err(ValidationError::message(format!(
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
/// [`ValidationError`] when `slot >= slots`.
pub(crate) fn bias_row(
    slots: u32,
    vocabulary: u32,
    slot: u32,
    bias: &[(u32, f32)],
    allowed: Option<&[u32]>,
) -> ValidationResult<Vec<f32>> {
    if slot >= slots {
        return Err(ValidationError::message(format!(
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
/// [`ValidationError`] when `columns` is not whole rows or exceeds `encoded`.
pub(crate) fn write_parameters(columns: &[f32], encoded: &mut [f32]) -> ValidationResult<()> {
    let width = PARAMETER_COLUMNS as usize;
    let bucket_rows = encoded.len() / width;
    if !columns.len().is_multiple_of(width) || columns.len() > encoded.len() {
        return Err(ValidationError::message(format!(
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

/// Writes adjustment flags/mask indices into `rows` (`[bucket_rows, 2]` U32) and returns packed
/// ban bitmasks (`[masks, ceil(vocabulary / 32)]` U32), merging per-row token ban lists (`banned`)
/// with pre-packed grammar ban masks (`ban_masks`).
///
/// # Errors
///
/// [`ValidationError`] when `biased`, `banned`, or `ban_masks` exceeds `bucket_rows`.
pub(crate) fn write_adjustments(
    biased: &[bool],
    banned: &[Vec<u32>],
    ban_masks: &[Vec<u32>],
    vocabulary: u32,
    rows: &mut [u32],
) -> ValidationResult<Vec<u32>> {
    let bucket_rows = rows.len() / 2;
    if biased.len() > bucket_rows || banned.len() > bucket_rows || ban_masks.len() > bucket_rows {
        return Err(ValidationError::message(format!(
            "adjustments of {} flagged, {} banning, and {} masked rows for a bucket of \
             {bucket_rows} rows",
            biased.len(),
            banned.len(),
            ban_masks.len(),
        )));
    }
    let words = ban_words(vocabulary) as usize;

    let mut masks = Vec::new();
    for row in 0..bucket_rows {
        let flagged = biased.get(row).copied().unwrap_or(false);
        rows[2 * row] = u32::from(flagged);

        let tokens = banned.get(row).map_or(&[][..], Vec::as_slice);
        let packed = ban_masks.get(row).map_or(&[][..], Vec::as_slice);
        if tokens.is_empty() && packed.is_empty() {
            rows[2 * row + 1] = NO_SLOT;
            continue;
        }
        if words == 0 {
            return Err(ValidationError::message(
                "banned tokens require a non-zero vocabulary",
            ));
        }

        let index = masks.len() / words;
        rows[2 * row + 1] = index as u32;
        masks.resize(masks.len() + words, 0_u32);
        let mask = &mut masks[index * words..];
        let copy_words = words.min(packed.len());
        mask[..copy_words].copy_from_slice(&packed[..copy_words]);
        for &token in tokens.iter().filter(|token| **token < vocabulary) {
            mask[(token / 32) as usize] |= 1 << (token % 32);
        }
    }
    Ok(masks)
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn write_adjustments_handles_zero_vocabulary_without_panicking() {
        let mut rows = vec![0_u32; 4];
        let masks = write_adjustments(&[false, true], &[vec![], vec![]], &[], 0, &mut rows)
            .expect("empty ban lists succeed when vocabulary is zero");
        assert!(masks.is_empty());
        assert_eq!(rows, vec![0, NO_SLOT, 1, NO_SLOT]);

        let err = write_adjustments(&[false], &[vec![1]], &[], 0, &mut rows[..2])
            .expect_err("non-empty banned tokens must be refused when vocabulary is zero");
        assert!(err.to_string().contains("non-zero vocabulary"));
    }

    #[test]
    fn write_adjustments_merges_banned_tokens_and_packed_grammar_ban_masks() {
        let mut rows = vec![0_u32; 4];
        // Row 0 has a packed grammar ban mask (bits 0 and 2 banned) plus banned token 5;
        // Row 1 has no bans.
        let masks = write_adjustments(
            &[false, true],
            &[vec![5], vec![]],
            &[vec![0b101], vec![]],
            32,
            &mut rows,
        )
        .expect("merged bans encode cleanly");
        assert_eq!(rows, vec![0, 0, 1, NO_SLOT]);
        assert_eq!(masks, vec![0b101 | (1 << 5)]);
    }
}

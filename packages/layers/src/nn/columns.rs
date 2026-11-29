//! The per-token columns a step's layers read of its tokens' places: each token's attention entry,
//! its position, its request's entry of an overwritten context's columns and its place among the
//! request's tokens of the step, as tensor expressions over the step's offsets and lengths, so a
//! captured graph reads no host value for them.

use crate::prelude::*;

/// One element of `value`, `[1]`, in `like`'s element type when it is I64 or U32 and I32
/// otherwise: an integer constant of a tensor expression, exact where a scalar operand would
/// pass through floating point. It is filled on the device, so the step's captured graph reads
/// no host value for it.
pub fn int(value: i64, like: &Tensor) -> Result<Tensor> {
    let dtype = match like.dtype() {
        DType::I64 => DType::I64,
        DType::U32 => DType::U32,
        _ => DType::I32,
    };
    like.full(&[1], dtype, value)
}

/// The tokens `0 .. tokens` as I32, computed on the device.
fn arange(tokens: usize, like: &Tensor) -> Result<Tensor> {
    like.arange(tokens, DType::I32)
}

/// For each of `tokens` packed tokens, the entry of `offsets` (`[entries + 1]` U32 packed
/// offsets) it lies in, clamped to the last entry, with the entry's first token and the first
/// token past it: `(entry, first, end)`, `[tokens]` each, the entry U32 and the bounds I32.
fn entries_of(offsets: &Tensor, tokens: usize) -> Result<(Tensor, Tensor, Tensor)> {
    use evoserve::primitives::Binary::{Ge, Minimum};

    let entries = offsets.len() - 1;
    let offsets = offsets.to_dtype(DType::I32)?;
    let token = arange(tokens, &offsets)?;

    // A token lies in the entry whose end is the first past it: the count of ends at or before
    // it.
    let ends = offsets.narrow(0, 1, entries)?;
    let entry = token
        .reshape(&[tokens, 1])?
        .binary(&ends.reshape(&[1, entries])?, Ge)?
        .to_dtype(DType::I32)?
        .sum(1)?
        .binary(&int(entries as i64 - 1, &offsets)?, Minimum)?
        .to_dtype(DType::U32)?;

    let first = offsets.narrow(0, 0, entries)?.take(&entry, 0)?;
    let end = ends.take(&entry, 0)?;
    Ok((entry, first, end))
}

/// The per-token columns a step's layers read.
pub struct Columns {
    /// `[tokens]` U32: the attention entry each token is of, its entry of the page tables.
    pub entry: Tensor,
    /// `[tokens]` I32: the token's position in its request's token order.
    pub position: Tensor,
    /// `[tokens]` U32: the entry of the token's request in an overwritten context's columns
    /// (`evoserve::context::Field::pages`), clamped to the last entry for a token past them.
    pub state_entry: Tensor,
    /// `[tokens]` U8 mask, as a comparison yields it: one for a token of a request entry, zero
    /// for a token past the last one, whose request keeps no state.
    pub live: Tensor,
    /// `[tokens]` I32: the tokens of the token's request entry before it, and after it.
    pub leading: Tensor,
    pub trailing: Tensor,
    /// `[tokens]` I32: the tokens of the token's attention entry before it.
    pub index: Tensor,
}

impl Columns {
    /// The columns of a step of `tokens` tokens in entries at `offsets` (`[entries + 1]`),
    /// whose entries have seen `lengths` tokens each (`[entries]`, the appended context's past
    /// half).
    pub fn new(offsets: &Tensor, lengths: &Tensor, tokens: usize) -> Result<Self> {
        use evoserve::primitives::Binary::{Add, Lt, Maximum, Sub};

        let token = arange(tokens, offsets)?;

        // An entry has seen `lengths` tokens, its new ones the last of them.
        let (entry, first, end) = entries_of(offsets, tokens)?;
        let seen = lengths.to_dtype(DType::I32)?.take(&entry, 0)?;
        let position = seen
            .binary(&end, Sub)?
            .binary(&token, Add)?
            .scalar(Maximum, 0.0)?;
        let index = token.binary(&first, Sub)?.scalar(Maximum, 0.0)?;

        // A token past the state's last entry is padding: its request keeps no state.
        let (state_entry, state_first, state_end) = entries_of(offsets, tokens)?;
        let live = token.binary(&state_end, Lt)?;
        let leading = token.binary(&state_first, Sub)?.scalar(Maximum, 0.0)?;
        let trailing = state_end
            .binary(&token, Sub)?
            .binary(&int(1, &token)?, Sub)?;

        Ok(Self {
            entry,
            position,
            state_entry,
            live,
            leading,
            trailing,
            index,
        })
    }
}

//! What the layers of a step read of its tokens' places: each token's attention entry, its
//! position, its request's entry of the overwritten context's columns and its place in it, and
//! each token's n-gram context, as tensor expressions over the step's offsets, lengths and slots.

use layers::prelude::*;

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

/// Each token's n-gram context, `[tokens, width + 1]` U32: the `width` ids before it, oldest
/// first, then its own, from the step's token `ids` and, for an entry's first tokens, from the
/// ids before the entry (`before`, `[entries, width]`).
pub fn ngram_context(ids: &Tensor, before: &Tensor, columns: &Columns) -> Result<Tensor> {
    use evoserve::primitives::Binary::{Add, Ge, Mul, Sub};

    let (tokens, entries, width) = (ids.len(), before.len(), before.width());
    let index = &columns.index;
    let token = arange(tokens, ids)?;
    let constant = |value: usize| int(value as i64, index);

    // The history the context is read from: every entry's ids before it, `width` an entry, then
    // the step's token ids.
    let history = concat(&[&before.reshape(&[entries * width])?, ids], 0)?;
    let own = token.binary(&constant(width * entries)?, Add)?;
    let before_entry = columns
        .entry
        .to_dtype(DType::I32)?
        .binary(&constant(width)?, Mul)?;

    let earlier = |back: usize| -> Result<Tensor> {
        // The token `back` before a token is the entry's own when the entry reaches that far
        // back, and the entry's history otherwise.
        let in_entry = own.binary(&constant(back)?, Sub)?;
        let in_context = before_entry
            .binary(index, Add)?
            .binary(&constant(width - back)?, Add)?;
        let at = index
            .binary(&constant(back)?, Ge)?
            .where_cond(&in_entry, &in_context)?;

        history.take(&at.to_dtype(DType::U32)?, 0)
    };

    let mut context = (1..=width).rev().map(earlier).collect::<Result<Vec<_>>>()?;
    context.push(ids.reshape(&[tokens])?);
    let columns: Vec<Tensor> = context
        .iter()
        .map(|column| column.reshape(&[tokens, 1]))
        .collect::<Result<_>>()?;
    concat(&columns.iter().collect::<Vec<_>>(), 1)
}

//! Each token's n-gram context, as a tensor expression over the step's ids and its columns
//! ([`Columns`]).

pub use layers::nn::{Columns, int};
use layers::prelude::*;

/// Each token's n-gram context, `[tokens, width + 1]` U32: the `width` ids before it, oldest
/// first, then its own, from the step's token `ids` and, for an entry's first tokens, from the
/// ids before the entry (`before`, `[entries, width]`).
pub fn ngram_context(ids: &Tensor, before: &Tensor, columns: &Columns) -> Result<Tensor> {
    use evoserve::primitives::Binary::{Add, Ge, Mul, Sub};

    let (tokens, entries, width) = (ids.len(), before.len(), before.width());
    let index = &columns.index;
    let token = ids.arange(tokens, DType::I32)?;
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

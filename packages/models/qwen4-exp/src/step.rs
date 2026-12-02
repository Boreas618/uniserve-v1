//! Each token's n-gram context, over the step's ids and its columns ([`Columns`]).

pub use layers::nn::{Columns, int};
use layers::prelude::*;

/// Each token's n-gram context, `[tokens, width + 1]` U32: the `width` ids before it, oldest
/// first, then its own, from the step's token `ids` and, for an entry's first tokens, from the
/// ids before the entry (`before`, `[entries, width]`).
pub fn ngram_context(ids: &Tensor, before: &Tensor, columns: &Columns) -> Result<Tensor> {
    layers::nn::ngram_context(ids, before, &columns.entry, &columns.index)
}

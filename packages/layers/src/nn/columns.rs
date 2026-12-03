//! The per-token columns a step's layers read of its tokens' places: each token's attention entry,
//! its position, its request's entry of an overwritten context's columns and its place among the
//! request's tokens of the step, as tensor expressions over the step's offsets and lengths, so a
//! captured graph reads no host value for them.

use evoserve::compute::{self, Arg, Grid, Source};

use crate::prelude::*;

const COLUMNS_CUDA: Source = Source::Cuda {
    files: &[
        evoserve::kernel_file!("columns_build.py", "columns/columns_build.py"),
        evoserve::kernel_file!("columns.cu", "columns/columns.cu"),
    ],
    module: "columns_build",
};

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
        Self::build(offsets, lengths, None, tokens)
    }

    /// Like [`Self::new`], masking `live` to zero for any entry whose `queries[e] == 0`
    /// (chained drafter passes where padding rows carry unit spans in `offsets`).
    pub fn with_queries(
        offsets: &Tensor,
        lengths: &Tensor,
        queries: &Tensor,
        tokens: usize,
    ) -> Result<Self> {
        Self::build(offsets, lengths, Some(queries), tokens)
    }

    fn build(
        offsets: &Tensor,
        lengths: &Tensor,
        queries: Option<&Tensor>,
        tokens: usize,
    ) -> Result<Self> {
        let entries = offsets
            .len()
            .checked_sub(1)
            .filter(|&n| n > 0)
            .ok_or_else(|| {
                Error::new(format!(
                    "columns: offsets of length {}, at least 2 expected",
                    offsets.len()
                ))
            })?;
        let offsets = offsets.contiguous()?;
        let lengths = lengths.contiguous()?;
        let has_queries = usize::from(queries.is_some());
        let queries_buf = match queries {
            Some(q) => q.contiguous()?,
            None => lengths.narrow(0, 0, lengths.len())?,
        };

        let mut entry = Tensor::temporary(&[tokens], DType::U32);
        let mut position = Tensor::temporary(&[tokens], DType::I32);
        let mut live = Tensor::temporary(&[tokens], DType::U8);
        let mut leading = Tensor::temporary(&[tokens], DType::I32);
        let mut trailing = Tensor::temporary(&[tokens], DType::I32);

        if tokens > 0 {
            let module = compute::module(COLUMNS_CUDA, &[])?;
            compute::launch(
                &module,
                Grid::linear(tokens.div_ceil(128)),
                &mut [
                    Arg::Read(&offsets),
                    Arg::Read(&lengths),
                    Arg::Read(&queries_buf),
                    Arg::Write(&mut entry),
                    Arg::Write(&mut position),
                    Arg::Write(&mut live),
                    Arg::Write(&mut leading),
                    Arg::Write(&mut trailing),
                    Arg::from(tokens),
                    Arg::from(entries),
                    Arg::from(has_queries),
                ],
            )?;
        }

        let state_entry = entry.narrow(0, 0, tokens)?;
        let index = leading.narrow(0, 0, tokens)?;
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

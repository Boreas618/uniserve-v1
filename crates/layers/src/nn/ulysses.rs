//! Sequence-parallel (Ulysses) row sharding and gathering helpers.

use uniserve::Result;
use uniserve::compute::collective;
use uniserve::mesh::{Axis, Split};
use uniserve::tensor::Tensor;

use crate::ops::{TensorExt, concat};

pub fn share_rows(tokens: usize, members: u32) -> usize {
    tokens.div_ceil(members.max(1) as usize)
}

pub fn share(rows: &Tensor, split: Split) -> Result<Tensor> {
    let (tokens, width) = (rows.len(), rows.width());
    let held = share_rows(tokens, split.parts);
    let first = split.index as usize * held;

    let own = tokens.saturating_sub(first).min(held);
    let padding = held - own;
    if padding == 0 {
        return rows.narrow(0, first, held)?.contiguous();
    }
    let zeros = rows.zeros_on(&[padding, width], rows.dtype())?;
    if own == 0 {
        return Ok(zeros);
    }
    concat(&[&rows.narrow(0, first, own)?, &zeros], 0)
}

pub fn gather(share: &Tensor, split: Split, tokens: usize) -> Result<Tensor> {
    if split.parts <= 1 {
        return share.narrow(0, 0, share.len());
    }
    let mut gathered = Tensor::temporary(
        &[split.parts as usize * share.len(), share.width()],
        share.dtype(),
    );
    collective::all_gather(Axis::Sequence, share, &mut gathered)?;
    gathered.narrow(0, 0, tokens)
}

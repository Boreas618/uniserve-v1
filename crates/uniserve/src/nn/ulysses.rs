//! The rows of a batch over a sequence split (Ulysses): each member holds a share of them, and
//! the members' shares, in member order, are the batch's rows padded to a multiple of the
//! members.

use crate::Result;
use crate::mesh::{Axis, Split};
use crate::runtime::collective;
use crate::tensor::Tensor;

/// Rows of one member's share of a sequence of `tokens` rows over `members` members.
pub fn share_rows(tokens: usize, members: u32) -> usize {
    tokens.div_ceil(members.max(1) as usize)
}

/// Member `split.index`'s share of the sequence `rows` (`[tokens, width]`): rows `index·r ..
/// (index + 1)·r` of the sequence padded with zero rows to `parts·r`, `r` being
/// [`share_rows`]. A share past the sequence's last row is zero rows alone.
///
/// # Errors
///
/// The kernels' refusal.
pub fn share(rows: &Tensor, split: Split) -> Result<Tensor> {
    let (tokens, width) = (rows.len(), rows.width());
    let held = share_rows(tokens, split.parts);
    let first = split.index as usize * held;

    // The sequence's own rows of the share, then the zero rows that pad it.
    let own = tokens.saturating_sub(first).min(held);
    let padding = held - own;
    if padding == 0 {
        return rows.narrow(0, first, held)?.contiguous();
    }
    let zeros = rows.zeros_on(&[padding, width], rows.dtype())?;
    if own == 0 {
        return Ok(zeros);
    }
    Tensor::concat(&[&rows.narrow(0, first, own)?, &zeros], 0)
}

/// The sequence of `tokens` rows whose share this member holds in `share`: every member's
/// share gathered in member order, the padding rows left out. Every member holds the same
/// result.
///
/// # Errors
///
/// The collective's refusal.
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

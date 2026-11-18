//! `adaptive_pool`: the audio encoder's head average and its adaptive width pooling, in one pass.
//!
//! The audio encoder's attention projection ends with two reductions:
//!
//! ```text
//! averaged  = attended.transpose(1, 2).mean(dim=2)          # [batch, frames, head_dim]: mean over heads
//! pooled    = F.adaptive_avg_pool1d(averaged, channels)     # [batch, frames, channels]: pool the width
//! ```
//!
//! Pooling to output `i` averages the input positions `start(i) .. end(i)` of a window, with
//! `start(i) = floor(i·width / output)` and `end(i) = ceil((i+1)·width / output)`; a window is never
//! empty. The checkpoint's own numbers narrow — 8 heads of 256 elements pooled to the 32 latent
//! channels, so each output averages 8 positions of all 8 heads — and the widening case (fewer
//! inputs than outputs) repeats a position, which is what adaptive pooling does.
//!
//! **The two reductions are fused**, because both land on the same element of the output:
//! `out[r, i]` is the mean over the window **and** over the heads. Mathematically the fused mean
//! equals the reference's two-step mean; the last bit of a result may differ where the two sums
//! round differently. The fusion is worth it because the alternative is two launches and an
//! intermediate the block would have to reserve.
//!
//! One program produces one element of the output: it walks the window for each head, so a program
//! reads a strided slice of the row. Rows are `[rows, heads, width]` contiguous.

use crate::Operator;
use crate::operand::Operand;

/// The arguments of one `adaptive_pool`.
#[derive(Clone, crate::Args)]
pub struct Args {
    /// `[rows, heads, width]`, contiguous: the attended values.
    pub x: Operand,
    /// `[rows, output]`, contiguous, in the input's element type.
    #[written]
    pub out: Operand,
}

/// The head average and the adaptive width pool of an attention projection.
pub struct AdaptivePool;

impl Operator for AdaptivePool {
    const NAME: &'static str = proto::module::operator::ADAPTIVE_POOL;

    type Args<'a> = Args;
}

//! The convolution: one operator for every rank and direction.
//!
//! A call names the input, the filter, an optional bias and the output, and the window the
//! operands cannot state: the direction, the stride, padding and dilation along each spatial axis,
//! the channel groups and the precision the products of FP32 operands may be formed in. The rank
//! is the input's: `[n, c, l]` is one spatial axis and `[n, c, d, h, w]` three. A transposed
//! convolution is the backward-data pass of the convolution it transposes.
//!
//! ```text
//! 3-d             input [n, c, d, h, w]  weight [k, c/groups, t, h, w]   out [n, k, od, oh, ow]
//! 1-d             input [n, c, l]        weight [k, c/groups, t]         out [n, k, ol]
//! transposed 1-d  input [n, c, l]        weight [c, k/groups, t]         out [n, k, ol]
//! ```
//!
//! The activations and the output are stored channel-first and contiguous, or both channels-last
//! (the channel axis innermost, the other axes row-major outside it); the filter is packed
//! `[out, in, taps…]` as a checkpoint stores it, in either order; the bias is contiguous.

use crate::Op;
use crate::operand::Operand;

/// The precision a convolution's products of FP32 operands may be formed in: a model's
/// declaration of the numerical result its stage is specified at, which every kernel of the
/// operator keeps.
///
/// The accumulation is FP32 in both. A product of 16-bit operands is exact in FP32 whatever this
/// says, so the declaration bears on FP32 operands alone.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub enum ProductPrecision {
    /// Every product of FP32 operands is formed in FP32.
    #[default]
    Exact,
    /// A product of FP32 operands may be formed from the operands rounded to TF32, eleven
    /// significant bits: a kernel may compute the stage this way and need not.
    Tf32,
}

crate::listed_enumerations!(ProductPrecision);

/// The arguments of a convolution, listed in field order (`uniserve::primitives::Conv`).
#[derive(Clone, crate::Args)]
#[listed]
pub struct Args {
    /// `[n, c, …]`, one or three spatial axes.
    pub input: Operand,
    /// The filter: `[k, c/groups, taps…]`, or `[c, k/groups, taps…]` transposed.
    pub weight: Operand,
    /// `[k]`, when the operation has a bias.
    pub bias: Option<Operand>,
    /// `[n, k, …]`, stored in the input's order.
    #[written]
    pub out: Operand,
    /// Whether the operation is a transposed convolution.
    pub transposed: bool,
    /// The step between output positions along each spatial axis, in the input's axis order; an
    /// axis past the rank is 1.
    pub stride: [u32; 3],
    /// The zero padding before (and after) the input along each spatial axis; an axis past the
    /// rank is 0.
    pub padding: [u32; 3],
    /// The spacing between filter taps along each spatial axis; an axis past the rank is 1.
    pub dilation: [u32; 3],
    /// How many channel groups the filter is split into.
    pub groups: u32,
    /// The precision the products of FP32 operands may be formed in.
    pub precision: ProductPrecision,
}

/// The convolution.
pub struct Conv;

impl Op for Conv {
    const NAME: &'static str = "conv";

    type Args<'a> = Args;
}

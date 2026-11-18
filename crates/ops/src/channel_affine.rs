//! `channel_affine`: one scale and one shift per channel.
//!
//! ```text
//! out[b, c, p] = x[b, c, p] · scale[c] + shift[c]
//! ```
//!
//! over a contiguous `[batch, channels, positions]` view, which is any contiguous tensor read with
//! its channel axis in the middle: the axes before the channel fold into `batch` and the ones after
//! it into `positions`. A latent restore (`latents * std + mean`) is the map.
//!
//! The product and the sum are two FP32 roundings, as two tensor operations compute them, and never
//! a fused multiply-add; the store rounds into the element type.

use crate::Operator;
use crate::operand::Operand;

/// The arguments of one `channel_affine`.
#[derive(Clone, crate::Args)]
pub struct Args {
    /// `[batch, channels, positions]`, contiguous.
    pub x: Operand,
    /// `[channels]`: each channel's factor.
    pub scale: Operand,
    /// `[channels]`: each channel's offset, added after the product.
    pub shift: Operand,
    /// `[batch, channels, positions]`, contiguous: the result; it may be `x` itself.
    #[written]
    pub out: Operand,
}

/// The per-channel affine map.
pub struct ChannelAffine;

impl Operator for ChannelAffine {
    const NAME: &'static str = proto::module::operator::CHANNEL_AFFINE;

    type Args<'a> = Args;
}

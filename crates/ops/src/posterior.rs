//! `posterior`: the VAE encoder's moments to the sample a condition reads, through its FP16 round trip.
//!
//! The condition encoder does not condition on the encoder's moments; it conditions on a *sample*
//! drawn from them and normalised. The chain, in order:
//!
//! ```text
//! log_variance = clamp(log_variance, -30, 20)
//! sample       = mean + exp(0.5 · log_variance) · noise
//! out          = round_to_f16(sample)                       // the FP16 round trip, stored as f32
//! ```
//!
//! Each step rounds in f32 and the round trip rounds again, so there are five roundings and the order
//! is the specification: `exp` after the clamp and the round trip after the sum are the two a fused
//! implementation drops first, and both change the tensor rather than its last bit. The clamp's bounds
//! are the reference's constants; `-30` is why an encoder variance of `1e-40` still conditions.
//!
//! The **per-channel affine is not here**. Normalising by `latents_std` and `latents_mean` is a
//! diagonal `1×1` convolution — the same layer a decoder composes for exactly this arithmetic — and
//! an operator that fused it would make this kernel's arithmetic depend on a weight layout. This
//! operator ends at the round trip; the caller applies the affine.
//!
//! The arithmetic above *is* the specification, so two implementations of it agree bit for bit or one
//! of them is wrong.

use crate::Operator;
use crate::operand::Operand;

/// The lower clamp of the log-variance, as the reference states it.
pub const CLAMP_MIN: f32 = -30.0;

/// The upper clamp of the log-variance, as the reference states it.
pub const CLAMP_MAX: f32 = 20.0;

/// The arguments of one sample.
///
/// All four views are `[positions, channels]` f32 and every one of them is read or written through
/// **its own two strides**. The reference's rasters are channel-major (`[channels, frames, rows,
/// columns]`, because that is what every convolution reads), so a caller there passes a row stride of
/// one and a channel stride of the position count; a channels-last caller passes the same two words
/// the other way round. Either way the moments' two halves are one buffer cut by an offset, with no
/// transpose and no second buffer. A stride pair may not land two elements on one address.
#[derive(Clone, ops::Args)]
pub struct Args {
    /// `[positions, channels]` f32: the mean half of the moments.
    pub mean: Operand,
    /// `[positions, channels]` f32: the log-variance half, clamped inside the kernel.
    pub log_variance: Operand,
    /// `[positions, channels]` f32: the draw, one per element.
    pub noise: Operand,
    /// `[positions, channels]` f32: the sample after the FP16 round trip.
    #[written]
    pub out: Operand,
}

/// The posterior sample of the encoder's moments.
pub struct Posterior;

impl Operator for Posterior {
    const NAME: &'static str = proto::module::operator::POSTERIOR;

    type Args<'a> = Args;
}

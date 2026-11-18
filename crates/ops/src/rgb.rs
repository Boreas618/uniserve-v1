//! `rgb_bytes`: the video path's last step, from a normalized float raster to 8-bit RGB.
//!
//! The decoder's raster is ImageNet-normalized channel-major (`[channels, frames, rows, columns]`,
//! the layout the VAE speaks), and the artifact is packed `[frames, rows, columns, channels]` bytes.
//! One arithmetic per element, but it is the step whose rounding is visible in the output, so the
//! quantization is written out rather than left to host code beside the graph:
//!
//! ```text
//! out[f, r, c, k] = quantize((input[k, f, r, c] · std[k] + mean[k]) · 255)
//!
//! quantize(scaled) = round_half_to_even(clamp(scaled, 0, 255))        as u8
//! ```
//!
//! **The arithmetic is FP32 throughout**, whatever the input's element type — a decoder emits f16
//! (its raster is `float16`, its own state buffer type), so f16 is the element type
//! this operator is declared for, with bf16 and f32 accepted because the arithmetic is the same
//! either way: the normalized pixels convert to `float32` before the de-normalization and the
//! clamp, and the same order matters here — a BF16 multiply then a BF16 add would round twice
//! inside a range of 255 worth of bytes.
//!
//! De-normalization is multiply then add, left to right: the encoder normalized as
//! `(v / 255 - mean) / std`, so `(x · std + mean) · 255` returns `v`, and no reassociation
//! (`x·std + mean` against `x·std + (mean)`, or folding the 255 into `std`) is the same floating
//! point expression. `round_half_to_even` is the reference's: ties go to the even neighbour, which is
//! what `numpy.rint` and Rust's `f32::round_ties_even` do.
//!
//! **`out` may be a sub-region of a larger raster, and so may `input`**: the write goes through
//! `out`'s own strides, so a channel tile placed inside a canvas is one launch rather than a pass and
//! a copy — which is what the decoder needs, since each decoded tile lands in a sub-region of one
//! clip raster. The rule is the crate's: the **innermost** axis is unit-strided (the channels of
//! `[frames, rows, columns, 3]`, the columns of the read side), **rows must not overlap** (each
//! outer stride is at least the next axis's extent times its stride), and every outer stride is
//! otherwise arbitrary. A transposed view is refused, because it would put a gather in the inner
//! loop for a layout nobody needs; where the strides are row-major the same loop vectorizes, so the
//! general form costs nothing in the common case.
//!
//! `mean` and `std` are **views, not host scalars**: they are the checkpoint's ImageNet constants,
//! published once as device weights and held by the layer, so no call re-uploads three floats and a
//! captured forward sees them as the memory it already has.
//!
//! The geometry is the views': the operation is elementwise, so no compiled program depends on the
//! frame count, the raster's sides or the element count, and all three are launch values, exactly
//! like `pcm_interleave`'s sample count.

use crate::Operator;
use crate::operand::Operand;

/// Channels of the packed output: the ImageNet constants' length, and the only value the reference's
/// de-normalization has constants for.
pub const CHANNELS: u32 = 3;

/// The arguments of one `rgb_bytes` launch.
#[derive(Clone, crate::Args)]
pub struct Args {
    /// `[channels, frames, rows, columns]` the normalized raster: the decoder's own element type
    /// (f16, bf16 or f32).
    pub input: Operand,
    /// `[channels]` f32: each channel's ImageNet mean, the addend of the de-normalization.
    pub mean: Operand,
    /// `[channels]` f32: each channel's ImageNet standard deviation, the multiplier.
    pub std: Operand,
    /// `[frames, rows, columns, channels]` u8: the packed image bytes.
    #[written]
    pub out: Operand,
}

/// The normalized raster to packed 8-bit RGB.
pub struct RgbBytes;

impl Operator for RgbBytes {
    const NAME: &'static str = proto::module::operator::RGB_BYTES;

    type Args<'a> = Args;
}

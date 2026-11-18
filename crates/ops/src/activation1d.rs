//! `Activation1d`: BigVGAN's anti-aliased activation, as one program (operator `activation1d`).
//!
//! An anti-aliased residual block of a BigVGAN-style vocoder ends in `Activation1d(SnakeBeta(C))`:
//! the activation evaluated at `ratio` times the signal's rate, between a Kaiser-windowed sinc
//! upsampler and a matching low-pass. Written out it is five stages:
//!
//! ```text
//! 1. replicate pad the signal by `kernel/ratio - 1` on each side
//! 2. a depthwise transposed convolution, stride `ratio`, `kernel` taps, no other padding, the
//!    filter expanded over channels — the ×ratio upsample
//! 3. crop `3·(kernel - ratio)/2` samples from each end, which leaves `length · ratio` samples
//! 4. SnakeBeta:  y = x + sin²(exp(alpha)·x) / (exp(beta) + 1e-9), per channel
//! 5. replicate pad by `kernel/2 - 1` and `kernel/2`, then a depthwise convolution of `kernel` taps
//!    at stride `ratio` — the ×ratio low-pass, `floor((padded - kernel)/ratio) + 1` samples
//! ```
//!
//! Four launches and two intermediate buffers if each stage is its own kernel, and the buffers are
//! `ratio` times the signal, which for a wide vocoder stage is its largest allocation by far. One
//! program keeps the upsampled signal inside the block that produced it and writes only the final
//! `[channels, length]` result, so this operator is the whole chain and it is the only form of it
//! the catalogue declares.
//!
//! At `ratio = 2` and `kernel = 12` the constants read as replicate pad `5`, crop `15` on each
//! side, low-pass pads `(5, 6)`. They are derived here rather than written as literals, because a
//! changed rate changes all four.
//!
//! Both lengths are launch values: a waveform's length follows the request's duration, so a
//! program compiled for it would be one per duration; a program is compiled for the tap count and
//! the ratio. The `ratio ×` factor of stage 2 is counted once, inside the upsample: a program that
//! forgets it is short by exactly `ratio`.
//!
//! The low-pass's output length is ATen's, not a divisibility rule:
//! `floor((padded - kernel)/ratio) + 1`, so a padded span the ratio does not divide still yields a
//! length, and a span shorter than the filter has nothing to convolve and is refused by name.

use crate::operand::Operand;
use crate::{Error, Operator, Result};

/// The reciprocal gain's floor, as the reference writes it: `exp(beta) + 1e-9`.
pub const BETA_FLOOR: f32 = 1e-9;

/// The replicate pad of stage 1 for a filter of `kernel` taps at `ratio`: `kernel/ratio - 1`
/// samples on each side.
pub fn upsample_pad(kernel: u64, ratio: u64) -> u64 {
    kernel / ratio - 1
}

/// The crop of stage 3 for a filter of `kernel` taps at `ratio`: `3·(kernel - ratio)/2` samples on
/// each side, which leaves `length·ratio`.
///
/// Derived from the transposed convolution's own length, `(length + 2p - 1)·ratio + kernel` with
/// `p` the pad of stage 1, so a changed rate changes it with no second constant.
pub fn crop(kernel: u64, ratio: u64) -> u64 {
    (3 * (kernel - ratio)) / 2
}

/// The low-pass's pads of stage 5 for a filter of `kernel` taps: `kernel/2 - 1` on the left and
/// `kernel/2` on the right.
pub fn lowpass_pads(kernel: u64) -> (u64, u64) {
    (kernel / 2 - 1, kernel / 2)
}

/// Samples after the low-pass for a signal of `length` samples through filters of `kernel` taps
/// at `ratio`: the upsampled `length · ratio` samples, filtered at stride `ratio`, which preserves
/// the length.
///
/// # Errors
///
/// [`lowpass_length`]'s refusal.
pub fn output_length(length: u64, kernel: u64, ratio: u64) -> Result<u64> {
    lowpass_length(length * ratio, kernel, ratio)
}

/// The low-pass's output length from an **unpadded** width: ATen's floor, and a refusal when the
/// padded span is shorter than the filter.
///
/// The pads are `kernel - 1` in total (`kernel/2 - 1` and `kernel/2`), so the span is
/// `width + kernel - 1` and the length is `floor((width - 1)/ratio) + 1`. Passing the padded span
/// here would add the pads twice and shift the length by `kernel`; a 4-sample signal with pads 5 and
/// 6 is a span of 15 and yields 2.
///
/// # Errors
///
/// An argument error when the padded span is shorter than the filter.
pub fn lowpass_length(width: u64, kernel: u64, ratio: u64) -> Result<u64> {
    let padded = width + kernel - 1;
    if padded < kernel {
        return Err(Error::argument(
            "activation1d",
            format!(
                "a {width}-sample signal padded to {padded} is shorter than the {kernel}-tap \
                 filter, so the low-pass has nothing to convolve"
            ),
        ));
    }
    Ok((padded - kernel) / ratio + 1)
}

/// The arguments of one fused activation.
#[derive(Clone, crate::Args)]
pub struct Args {
    /// `[channels, length]` the signal entering the block: FP32, BF16 or F16.
    pub values: Operand,
    /// `[channels]` SnakeBeta's `alpha`, FP32, in log space as the checkpoint stores it.
    pub alpha: Operand,
    /// `[channels]` SnakeBeta's `beta`, FP32, in log space.
    pub beta: Operand,
    /// `[1, 1, kernel]` the transposed convolution's filter, one filter shared by every channel and
    /// expanded over channels by the program; an even number of taps, no fewer than `ratio`.
    pub filter_up: Operand,
    /// `[1, 1, kernel]` the low-pass's filter.
    pub filter_down: Operand,
    /// `[channels, length]` the result; the length is preserved by the chain ([`output_length`]).
    #[written]
    pub out: Operand,
    /// The upsample's stride and the low-pass's stride.
    pub ratio: u32,
}

/// The decoder's upsampled SnakeBeta and its low-pass, as one program.
pub struct Activation1d;

impl Operator for Activation1d {
    const NAME: &'static str = proto::module::operator::ACTIVATION1D;

    type Args<'a> = Args;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_constants_are_the_envelopes_read_back() {
        // ratio 2, kernel 12: replicate pad 5, crop 15 a side, low-pass pads (5, 6), derived rather
        // than written.
        assert_eq!(upsample_pad(12, 2), 5);
        assert_eq!(crop(12, 2), 15);
        assert_eq!(lowpass_pads(12), (5, 6));
    }

    #[test]
    fn the_chain_preserves_the_length_and_the_floor_decides_the_rest() {
        // 100 samples, ×2 upsample, 12-tap low-pass at stride 2: the padded span is 211, so
        // `floor(199/2) + 1 = 100` and the block is width-preserving as the reference is.
        assert_eq!(output_length(100, 12, 2).unwrap(), 100);
        for length in 1..64 {
            assert_eq!(output_length(length, 12, 2).unwrap(), length);
        }
        // A span the ratio does not divide still floors, and the boundary is the filter's length:
        // the argument is the *unpadded* width and the pads are derived inside; a 4-sample signal's
        // pads make a span of 15.
        assert_eq!(lowpass_length(4, 12, 2).unwrap(), 2);
        assert_eq!(lowpass_length(200, 12, 2).unwrap(), 100);
        assert_eq!(lowpass_length(1, 12, 2).unwrap(), 1);
        assert!(lowpass_length(0, 12, 2).is_err());
    }
}

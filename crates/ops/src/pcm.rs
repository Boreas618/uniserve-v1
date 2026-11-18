//! `pcm_interleave`: a waveform's last step, from two float channels to interleaved i16.
//!
//! A waveform ends with one `[samples]` float channel per side, and the artifact is 16-bit PCM with
//! the sides interleaved — left, right, left, right. Writing it is one arithmetic per sample, but it
//! is the step whose rounding is audible if it is wrong, so it is a device program with the
//! quantization written out rather than host code beside the graph:
//!
//! ```text
//! out[j, 0] = quantize(left[j])
//! out[j, 1] = quantize(right[j])
//!
//! quantize(x) = round_half_to_even(clamp(x, -1, 1) · 32767)      as i16
//! ```
//!
//! `clamp` is the reference's: an out-of-range sample is a decoder artifact clipped at full scale,
//! not a wrapping overflow. `round_half_to_even` is the reference's too — ties go to the even
//! neighbour, which is what `numpy.rint`/Rust's `f32::round_ties_even` do and what the whole-chain
//! comparison is against, so a program that rounds ties away from zero differs on exactly the half
//! samples and nowhere else.
//!
//! The sample count is a launch value: a request's duration varies while the program's arithmetic
//! does not, so one compiled module serves every clip.

use crate::Operator;
use crate::operand::Operand;

/// The arguments of one interleave.
#[derive(Clone, crate::Args)]
pub struct Args {
    /// `[samples]` the left channel, FP32: the decoder's own output.
    pub left: Operand,
    /// `[samples]` the right channel, FP32.
    pub right: Operand,
    /// `[samples, 2]` i16 interleaved output.
    #[written]
    pub out: Operand,
    /// Samples per channel.
    pub samples: u32,
}

/// Quantize two float channels into interleaved 16-bit PCM.
pub struct PcmInterleave;

impl Operator for PcmInterleave {
    const NAME: &'static str = proto::module::operator::PCM_INTERLEAVE;

    type Args<'a> = Args;
}

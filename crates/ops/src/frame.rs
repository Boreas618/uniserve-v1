//! The causal padding of a video convolution, and the normalization its pre-activation needs.
//!
//! A causal 3D convolution over `[batch, channels, frames, height, width]` reads its input padded on
//! both sides of height and width and preceded by `front` zero frames, so no output frame depends on
//! a later input frame. The pad is the eager `F.pad` composition's own: the rows and columns beside
//! the source are mirrored or replicated, and the frames before it are zero.
//!
//! ```text
//! frame_pad        out = pad(values)                         arbitrary input strides
//! frame_moments    mean, rstd = group statistics of each frame
//! frame_norm_pad   out = pad(silu(group_norm(values)))       moments read, one further pass
//! ```
//!
//! `frame_pad` is the "replicate pad" and is the whole of the padding a video VAE's convolutions
//! need. `frame_moments` reduces each frame's channel groups with PyTorch's Welford tree, and
//! `frame_norm_pad` writes the normalized, activated and padded input in one pass, which is the
//! fused operator the design calls for.
//!
//! A frame is stored channel-first (`[batch, channels, frames, height, width]` row-major) or
//! channels-last (a pixel's channels contiguous, [`channels_last_strides`]); the logical axes keep
//! their meaning in both and the order lives in the strides.

use crate::Operator;
use crate::operand::Operand;

/// The arguments of `frame_pad`.
#[derive(Clone, crate::Args)]
pub struct FramePadArgs {
    /// `[batch, channels, frames, height, width]`, any strides, channel-first or
    /// channels-last: the kernel walks both operands through the strides it is given.
    pub values: Operand,
    /// `[batch, channels, frames + front, height + top + bottom, width + left + right]`, contiguous
    /// or channels-last.
    #[written]
    pub out: Operand,
    /// Output rows above the source.
    pub top: u64,
    /// Output columns left of the source.
    pub left: u64,
    /// Zero frames written before the source.
    pub front: u64,
    /// Mirror the rows and columns beside the source instead of replicating them.
    pub reflect: bool,
}

/// The causal padding of a video convolution's input.
pub struct FramePad;

impl Operator for FramePad {
    const NAME: &'static str = proto::module::operator::FRAME_PAD;

    type Args<'a> = FramePadArgs;
}

/// The arguments of `frame_moments`.
#[derive(Clone, crate::Args)]
pub struct FrameMomentsArgs {
    /// `[batch, channels, frames, height, width]` FP32, channel-first or channels-last.
    pub values: Operand,
    /// `[batch · frames, groups]` FP32: receives each frame's group means.
    #[written]
    pub mean: Operand,
    /// `[batch · frames, groups]` FP32: receives each frame's reciprocal standard deviations.
    #[written]
    pub rstd: Operand,
    /// Normalization groups per frame.
    pub groups: u64,
    /// The epsilon added to the variance before its reciprocal square root.
    pub eps: f32,
}

/// The per-frame group statistics of a video convolution's input.
pub struct FrameMoments;

impl Operator for FrameMoments {
    const NAME: &'static str = proto::module::operator::FRAME_MOMENTS;

    type Args<'a> = FrameMomentsArgs;
}

/// The arguments of `frame_norm_pad`.
///
/// The normalization is the one PyTorch's group norm takes for the parameters and the frame:
/// with the affine parameters when `weight` and `bias` are present, without them otherwise, and
/// its single-pixel expressions for frames of one pixel.
#[derive(Clone, crate::Args)]
pub struct FrameNormPadArgs {
    /// `[batch, channels, frames, height, width]` FP32, each frame's pixels of one channel
    /// contiguous.
    pub values: Operand,
    /// `[batch · frames, groups]` FP32: the frame's group means.
    pub mean: Operand,
    /// `[batch · frames, groups]` FP32: the frame's reciprocal standard deviations.
    pub rstd: Operand,
    /// `[channels]` FP32: the learned weight, present together with the bias.
    pub weight: Option<Operand>,
    /// `[channels]` FP32: the learned bias, present together with the weight.
    pub bias: Option<Operand>,
    /// The padded output, contiguous or channels-last.
    #[written]
    pub out: Operand,
    /// Normalization groups per frame.
    pub groups: u64,
    /// Output rows above the source.
    pub top: u64,
    /// Output columns left of the source.
    pub left: u64,
    /// Zero frames written before the source.
    pub front: u64,
    /// Mirror the padded rows and columns instead of replicating them.
    pub reflect: bool,
}

/// The padded, normalized and activated input of a video convolution.
pub struct FrameNormPad;

impl Operator for FrameNormPad {
    const NAME: &'static str = proto::module::operator::FRAME_NORM_PAD;

    type Args<'a> = FrameNormPadArgs;
}

/// The strides of a frame of extents `dims`, `[batch, channels, frames, height, width]`, stored
/// channels-last.
///
/// The logical axes keep their meaning and the order lives in the strides: a pixel's channels are
/// contiguous, so the channel axis' stride is 1 and a pixel is a channel count away from the next.
pub fn channels_last_strides(dims: [u64; 5]) -> [u64; 5] {
    let [_, channels, frames, height, width] = dims;
    [
        channels * frames * height * width,
        1,
        height * width * channels,
        width * channels,
        channels,
    ]
}

/// Whether `out` is stored channels-last: exactly the channels-last order and not the contiguous
/// one.
///
/// The view's vector decides. A frame one channel wide has two different vectors for one memory
/// order — the row-major one still steps the channel axis a whole frame — and a kernel stores
/// through whichever vector it was handed, so reading the extent instead of the vector would let one
/// buffer run two ways in one deployment.
pub fn is_channels_last(out: &Operand) -> bool {
    // Only a five-axis frame has a channels-last order.
    let Ok(dims) = <[usize; 5]>::try_from(out.dims()) else {
        return false;
    };
    let channels_last = channels_last_strides(dims.map(|dim| dim as u64));
    let strides = out.strides().iter().map(|&stride| stride as u64);

    strides.eq(channels_last) && !out.is_row_major()
}

#[cfg(test)]
mod tests {
    use super::*;
    use platform::DevicePtr;
    use tensor::DType;

    fn view(shape: &[u64], strides: &[u64]) -> Operand {
        Operand::with_strides(DevicePtr::from_address(0x1000), DType::F32, shape, strides)
    }

    #[test]
    fn the_order_of_a_frame_is_read_off_its_strides() {
        let channel_first = view(&[1, 4, 3, 2, 5], &[120, 30, 10, 5, 1]);
        let channels_last = view(&[1, 4, 3, 2, 5], &[120, 1, 40, 20, 4]);
        assert!(!is_channels_last(&channel_first));
        assert!(is_channels_last(&channels_last));
        // A frame one channel wide is the interesting case: both orders describe the same memory,
        // because the channel axis holds nothing to reorder, yet the two stride vectors differ -
        // the row-major one still steps the channel axis a whole frame. The vector decides, so the
        // layout a caller builds is the layout that runs.
        let single_first = view(&[1, 1, 3, 2, 5], &[30, 30, 10, 5, 1]);
        let single_last = view(&[1, 1, 3, 2, 5], &[30, 1, 10, 5, 1]);
        assert!(single_first.is_row_major());
        assert_eq!(channels_last_strides([1, 1, 3, 2, 5]), [30, 1, 10, 5, 1]);
        assert_ne!(single_first.strides(), single_last.strides());
        assert!(!is_channels_last(&single_first));
        assert!(is_channels_last(&single_last));
    }
}

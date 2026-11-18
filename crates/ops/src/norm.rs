//! Row-wise normalizations and the softmax over a row.
//!
//! Each of these reduces over the last axis of its input and writes one value per element:
//!
//! ```text
//! rms_norm         out = x · rsqrt(mean(x²) + eps) · weight,  statistics in FP32
//! add_rms_norm     residual = x + residual; out = rms_norm(residual)
//! gated_rms_norm   out = rms_norm(x) · silu(z)
//! layer_norm       out = (x − mean(x)) · rsqrt(var(x) + eps) · weight + bias
//! softmax          out = exp(x − max(x)) / Σ exp(x − max(x))
//! ```
//!
//! A checkpoint may store an RMS normalization's weight zero-centred, the normalized row scaled
//! by `x̂ · (1 + w)`: `rms_norm` and `add_rms_norm` read such a weight unchanged and add
//! the one in FP32 when their call says [`centred`](RmsNormArgs::centred), so the product is the
//! reference's and no rounded `1 + w` is ever stored.
//!
//! One program handles one row and loads its whole row before storing, so the output may alias the
//! input. `add_rms_norm` adds in FP32 and rounds once on the way to the output dtype, which is the
//! fused residual normalization every model here uses.

use crate::Operator;
use crate::operand::Operand;

/// The arguments of `rms_norm`.
#[derive(Clone, crate::Args)]
pub struct RmsNormArgs {
    /// `[rows, columns]`.
    pub x: Operand,
    /// `[groups · columns]`, the per-channel scale of each gain row, contiguous: row `i` of the
    /// input is scaled by gain row `i mod groups`. One gain row every row shares; the streams of
    /// a hyper-connected residual each have their own.
    pub weight: Operand,
    /// `[rows, columns]`.
    #[written]
    pub out: Operand,
    /// The variance floor.
    pub eps: f32,
    /// Whether the weight is stored zero-centred: the row is scaled by `1 + weight`.
    pub centred: bool,
}

/// Row-wise RMS normalization.
pub struct RmsNorm;

impl Operator for RmsNorm {
    const NAME: &'static str = proto::module::operator::RMS_NORM;

    type Args<'a> = RmsNormArgs;
}

/// The arguments of `add_rms_norm`.
#[derive(Clone, crate::Args)]
pub struct AddRmsNormArgs {
    /// `[rows, columns]`, this layer's output before the residual add.
    pub x: Operand,
    /// `[rows, columns]`, the residual stream.
    pub residual: Operand,
    /// `[columns]`, the per-channel scale.
    pub weight: Operand,
    /// `[rows, columns]`, the normalized row.
    #[written]
    pub out: Operand,
    /// `[rows, columns]`, the updated residual `x + residual`.
    #[written]
    pub residual_out: Operand,
    /// The variance floor.
    pub eps: f32,
    /// Whether the weight is stored zero-centred: the row is scaled by `1 + weight`.
    pub centred: bool,
}

/// Residual add fused into a row-wise RMS normalization.
pub struct AddRmsNorm;

impl Operator for AddRmsNorm {
    const NAME: &'static str = proto::module::operator::ADD_RMS_NORM;

    type Args<'a> = AddRmsNormArgs;
}

/// The arguments of `gated_rms_norm`.
#[derive(Clone, crate::Args)]
pub struct GatedRmsNormArgs {
    /// `[rows, columns]`, contiguous: the rows normalized.
    pub x: Operand,
    /// `[rows, columns]`, contiguous: the gate each normalized element is multiplied by through
    /// the call's activation.
    pub gate: Operand,
    /// `[columns]`, the per-channel scale.
    pub weight: Operand,
    /// `[rows, columns]`, contiguous: receives `x · rsqrt(mean(x²) + eps) · weight · act(gate)`.
    #[written]
    pub out: Operand,
    /// The variance floor.
    pub eps: f32,
    /// Whether the gate passes through a sigmoid in place of the SiLU: `x̂ · w · sigmoid(z)`
    /// rather than `x̂ · w · silu(z)`.
    pub sigmoid: bool,
}

/// RMS normalization gated by the SiLU of a second input, normalized before it is gated: the output
/// norm of a gated delta network (FLA's `RMSNormGated` with `norm_before_gate`).
///
/// One program normalizes one row; the statistics, the scale, the SiLU and the product are FP32 and
/// the output rounds once.
pub struct GatedRmsNorm;

impl Operator for GatedRmsNorm {
    const NAME: &'static str = proto::module::operator::GATED_RMS_NORM;

    type Args<'a> = GatedRmsNormArgs;
}

/// The arguments of `layer_norm`.
#[derive(Clone, crate::Args)]
pub struct LayerNormArgs {
    /// `[rows, columns]`.
    pub x: Operand,
    /// `[columns]`, the per-channel scale.
    pub weight: Operand,
    /// `[columns]`, the per-channel shift, when the layer has one.
    pub bias: Option<Operand>,
    /// `[rows, columns]`.
    #[written]
    pub out: Operand,
    /// The variance floor.
    pub eps: f32,
}

/// Row-wise layer normalization: mean and variance over the whole row.
pub struct LayerNorm;

impl Operator for LayerNorm {
    const NAME: &'static str = proto::module::operator::LAYER_NORM;

    type Args<'a> = LayerNormArgs;
}

/// The arguments of `softmax`.
#[derive(Clone, crate::Args)]
pub struct SoftmaxArgs {
    /// `[rows, columns]`.
    pub x: Operand,
    /// `[rows, columns]`.
    #[written]
    pub out: Operand,
}

/// Softmax over the last axis: a row that sums to one. A row may be a whole vocabulary.
pub struct Softmax;

impl Operator for Softmax {
    const NAME: &'static str = proto::module::operator::SOFTMAX;

    type Args<'a> = SoftmaxArgs;
}

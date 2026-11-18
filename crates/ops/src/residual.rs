//! The residual stream's normalization: a channel-scaled update folded into it, and the rows that
//! follow.
//!
//! A transformer block adds a projection's output back into the residual stream with one learned
//! scale per channel and then normalizes. The eager code expresses that as several elementwise
//! kernels and a reduction; here each composition is one operator, so a block reads the residual
//! once:
//!
//! ```text
//! scaled_add                   t = β · t + α · s
//! scaled_residual              h = h + (u + b) · scale
//! scaled_residual_rms_norm     h = h + (u + b) · scale;  out = rms(h) · weight
//! scaled_residual_layer_norm   out = layer_norm(h + (u + b) · scale) · weight + bias
//! weighted_rms_norm            out = rms(h) · weight
//! ```
//!
//! The sum and the normalization's statistics stay in FP32 until the store, which is what the eager
//! expression rounds; `scaled_residual_rms_norm` normalizes the *unrounded* sum while storing the
//! rounded one, as the reference does. A launch may also record each program's largest normalized
//! magnitude, an FP32 vector the caller reduces.
//!
//! The residual and the rows a projection reads may be two element types: a block may hold
//! its stream in FP32 while its projections read and write FP16, which is what a reference's
//! autocast does to these same kernels. The residual's type is also the learned vectors', and the
//! update and the normalized rows share the activation type, which the output states.

use crate::Operator;
use crate::operand::Operand;

/// The arguments of `weighted_rms_norm`.
#[derive(Clone, crate::Args)]
pub struct WeightedRmsNormArgs {
    /// `[rows, columns]`, contiguous.
    pub x: Operand,
    /// `[columns]`: the learned scale, of the rows' element type.
    pub weight: Operand,
    /// `[rows, columns]`: receives the normalized rows, in the activation type, which may be
    /// narrower than the rows'.
    #[written]
    pub out: Operand,
    /// The epsilon added to the mean square.
    pub eps: f32,
    /// `[rows]`, FP32: each row's largest normalized magnitude, when the call records it.
    #[written]
    pub partials: Option<Operand>,
}

/// The weighted RMS normalization of whole rows.
pub struct WeightedRmsNorm;

impl Operator for WeightedRmsNorm {
    const NAME: &'static str = proto::module::operator::WEIGHTED_RMS_NORM;

    type Args<'a> = WeightedRmsNormArgs;
}

/// The arguments of `scaled_residual_rms_norm`.
#[derive(Clone, crate::Args)]
pub struct ScaledResidualRmsNormArgs {
    /// `[rows, columns]`, contiguous: the residual, updated in place.
    #[written]
    pub hidden: Operand,
    /// `[rows, columns]`, contiguous: the block's output, in the activation type.
    pub update: Operand,
    /// `[columns]`: the update's bias, when it has one.
    pub update_bias: Option<Operand>,
    /// `[columns]` per channel, or `[1]` for one factor over the whole stream.
    ///
    /// A diffusion solver's step rewrites its residual stream with one device scalar per
    /// `(layout, step)`, and a `[columns]` view would have to be materialized per step, which is a
    /// per-step upload. So a scale of one element is the broadcast form, read for every column.
    pub scale: Operand,
    /// `[columns]`: the normalization's learned scale.
    pub weight: Operand,
    /// `[rows, columns]`: receives the normalized unrounded sum, in the activation type.
    #[written]
    pub out: Operand,
    /// The epsilon added to the mean square.
    pub eps: f32,
    /// `[rows]`, FP32: each row's largest normalized magnitude, when the call records it.
    #[written]
    pub partials: Option<Operand>,
}

/// Fold a channel-scaled update into the residual and store its RMS rows.
pub struct ScaledResidualRmsNorm;

impl Operator for ScaledResidualRmsNorm {
    const NAME: &'static str = proto::module::operator::SCALED_RESIDUAL_RMS_NORM;

    type Args<'a> = ScaledResidualRmsNormArgs;
}

/// The arguments of `scaled_residual_layer_norm`.
#[derive(Clone, crate::Args)]
pub struct ScaledResidualLayerNormArgs {
    /// `[rows, columns]`, contiguous: the residual, unchanged by the launch.
    pub hidden: Operand,
    /// `[rows, columns]`, contiguous: the block's output, in the activation type.
    pub update: Operand,
    /// `[columns]`: the update's bias, when it has one.
    pub update_bias: Option<Operand>,
    /// `[columns]` per channel, or `[1]` for one factor over the whole stream.
    pub scale: Operand,
    /// `[columns]`: the normalization's learned scale.
    pub weight: Operand,
    /// `[columns]`: the normalization's learned bias.
    pub bias: Operand,
    /// `[rows, columns]`: receives the normalized rows, in the activation type.
    #[written]
    pub out: Operand,
    /// The epsilon added to the variance.
    pub eps: f32,
    /// `[rows]`, FP32: each row's largest normalized magnitude, when the call records it.
    #[written]
    pub partials: Option<Operand>,
}

/// Store the layer-normalized rows of a scaled residual without updating it.
pub struct ScaledResidualLayerNorm;

impl Operator for ScaledResidualLayerNorm {
    const NAME: &'static str = proto::module::operator::SCALED_RESIDUAL_LAYER_NORM;

    type Args<'a> = ScaledResidualLayerNormArgs;
}

/// The arguments of `scaled_residual`.
#[derive(Clone, crate::Args)]
pub struct ScaledResidualArgs {
    /// `[rows, columns]`, contiguous: the residual, updated in place.
    #[written]
    pub hidden: Operand,
    /// `[rows, columns]`, contiguous: the block's output.
    pub update: Operand,
    /// `[columns]`: the update's bias, when it has one.
    pub update_bias: Option<Operand>,
    /// `[columns]`: one factor per channel.
    pub scale: Operand,
}

/// Add a channel-scaled, optionally biased update into the residual.
pub struct ScaledResidual;

impl Operator for ScaledResidual {
    const NAME: &'static str = proto::module::operator::SCALED_RESIDUAL;

    type Args<'a> = ScaledResidualArgs;
}

/// The arguments of `sigmoid_gated_add`.
#[derive(Clone, crate::Args)]
pub struct SigmoidGatedAddArgs {
    /// `[rows, columns]`, contiguous: the target, updated in place.
    #[written]
    pub target: Operand,
    /// `[rows, columns]`, contiguous: the update the gate scales.
    pub update: Operand,
    /// `[rows, 1]`, contiguous: each row's gate logit.
    pub gate: Operand,
}

/// `target[r] ← target[r] + sigmoid(gate[r]) · update[r]`: a row's update scaled by the sigmoid of
/// its own scalar logit, as a gated shared expert joins the routed ones.
///
/// The sigmoid, the product and the sum are FP32 and the target rounds once.
pub struct SigmoidGatedAdd;

impl Operator for SigmoidGatedAdd {
    const NAME: &'static str = proto::module::operator::SIGMOID_GATED_ADD;

    type Args<'a> = SigmoidGatedAddArgs;
}

/// The arguments of `scaled_add`.
#[derive(Clone, crate::Args)]
pub struct ScaledAddArgs {
    /// `[rows, columns]`, contiguous: the target, updated in place.
    #[written]
    pub target: Operand,
    /// `[rows, columns]`, contiguous: the source, the same shape as the target and of its own
    /// element type.
    pub source: Operand,
    /// The source's coefficient, a host value: no upload, no view.
    pub alpha: f32,
    /// The target's coefficient, a host value.
    pub beta: f32,
}

/// `target ← β · target + α · source`, in place on the target.
///
/// A diffusion solver's Euler step: the latent is scaled by the schedule's coefficient and the
/// model's velocity added at its own, so the two operands may have different element types on
/// purpose (a BF16 accumulator stepped by an FP32 source). The products and the sum are computed in
/// FP32 and stored once into the target's type.
///
/// It is not [`ScaledResidual`]: that one adds a *channel-scaled, optionally biased* update into a
/// running residual stream (`h + (u + b) · scale`, one scale per channel, and no coefficient on the
/// residual itself). Here both coefficients are per-call host scalars and the target's own value is
/// scaled. Neither is the other with a flag set.
pub struct ScaledAdd;

impl Operator for ScaledAdd {
    const NAME: &'static str = proto::module::operator::SCALED_ADD;

    type Args<'a> = ScaledAddArgs;
}

//! The diffusion transformer's modulation pair: an indexed RMS modulation and the gated residual.
//!
//! A diffusion transformer conditions each block on a timestep embedding: it selects one row of
//! shift, scale and gate vectors per activation row, normalizes the row, applies that row's affine
//! transform, and folds a gated update into the residual stream:
//!
//! ```text
//! gated_residual       u = h + gate[i] · u            (stored into u, one rounding each)
//! modulated_rms_norm   x = v + gate[i] · u            (with an update: the residual that x receives)
//!                      n = x · rsqrt(mean(x²) + eps) · weight
//!                      out = n · (1 + scale[i]) + shift[i]
//! ```
//!
//! `i` is `row_indices[row]`, and the three modulation vectors are indexed along their leading axis,
//! whose stride their operands carry: one row of the parameters serves many activation rows, and
//! experts or timestep groups are laid out along that axis. Every intermediate rounds to the
//! activation dtype, as the eager expression does;
//! only the statistics of the mean square accumulate in FP32.
//!
//! One program handles one activation row in `modulated_rms_norm` and loads the whole row before
//! storing, so `out` may alias `value`. It may also write the residual it normalized back into
//! `update` and copy the normalized source into `retain`, so a block reads each activation once.
//! An E4M3 output carries one FP32 dequantization scale per row, the row's largest magnitude over
//! 448, which keeps every value inside the format.

use crate::Operator;
use crate::operand::Operand;

/// The arguments of `modulated_rms_norm`.
///
/// The three modulation vectors are `[parameters, width]` with `width` unit-strided; the kernel
/// addresses a parameter row from the leading axis alone, through each table's own leading stride.
/// `update` and `gate` are present together: the block folds the gated update into the activation
/// first.
#[derive(Clone, ops::Args)]
pub struct Args {
    /// `[rows, width]`, contiguous: the activation row the mean square reduces.
    pub value: Operand,
    /// `[rows, width]`, contiguous; receives the residual `value + gate[i] · update`.
    #[written]
    pub update: Option<Operand>,
    /// `[parameters, width]`, unit-strided per channel: the gates of the gated update.
    pub gate: Option<Operand>,
    /// `[width]`: the learned scale of the normalized row.
    pub weight: Operand,
    /// `[parameters, width]`, unit-strided per channel: the per-row shift.
    pub shift: Operand,
    /// `[parameters, width]`, unit-strided per channel: the per-row scale offset.
    pub scale: Operand,
    /// `[rows]`: the parameter row of each activation row.
    pub row_indices: Operand,
    /// `[rows, width]`, contiguous: the activation's element type, or E4M3 with a per-row scale.
    #[written]
    pub out: Operand,
    /// `[rows]`, FP32: the E4M3 dequantization scale of each row, present exactly when `out` is
    /// E4M3.
    #[written]
    pub output_scale: Option<Operand>,
    /// `[rows, width]`, contiguous, in `out`'s element type: receives the normalized source row.
    #[written]
    pub retain: Option<Operand>,
    /// The epsilon added to the mean square before the reciprocal square root.
    pub epsilon: f32,
}

/// The indexed RMS modulation of a diffusion block.
pub struct ModulatedRmsNorm;

impl Operator for ModulatedRmsNorm {
    const NAME: &'static str = proto::module::operator::MODULATED_RMS_NORM;

    type Args<'a> = Args;
}

/// The arguments of `gated_residual`.
#[derive(Clone, ops::Args)]
pub struct GatedResidualArgs {
    /// `[rows, width]`, contiguous: the residual stream.
    pub hidden: Operand,
    /// `[rows, width]`, contiguous; receives `hidden + gate[i] · update`.
    #[written]
    pub update: Operand,
    /// `[parameters, width]`, unit-strided per channel: the per-row gates.
    pub gate: Operand,
    /// `[rows]`: the parameter row of each activation row.
    pub row_indices: Operand,
}

/// The gated residual of a diffusion block: the gated product rounds, then the residual sum rounds.
pub struct GatedResidual;

impl Operator for GatedResidual {
    const NAME: &'static str = proto::module::operator::GATED_RESIDUAL;

    type Args<'a> = GatedResidualArgs;
}

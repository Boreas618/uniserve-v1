//! Normalization over rows: RMS normalization (`out = x · rsqrt(mean(x²) + eps) · gain`).
//!
//! The gain of an RMS normalization is its weight, or one plus its weight when the checkpoint
//! stores the scale zero-centred (Gemma, Qwen3-Next and Qwen3.5 write `x̂ · (1 + w)`): the one is
//! added in FP32, so no rounded `1 + w` is ever stored. Every statistic is formed in FP32, and
//! each output is rounded once into its element type.

use ops::norm::{RmsNorm, RmsNormArgs};
use ops::residual::{WeightedRmsNorm, WeightedRmsNormArgs};
use tensor::{D, DType, Device, Tensor};

use crate::error::{Error, Result};
use crate::functional::common::{Fused, as_rows, columns, compute, like_rows};

/// `rows`, FP32 `[..., columns]`, scaled by the reciprocal root of each row's mean square plus
/// `eps`.
fn rms_scaled(rows: &Tensor, eps: f32) -> Result<Tensor> {
    let mean_square = rows.sqr()?.mean_keepdim(D::Minus1)?;
    let scale = (mean_square + f64::from(eps))?.sqrt()?.recip()?;

    Ok(rows.broadcast_mul(&scale)?)
}

/// The FP32 gain a row is multiplied by: the weight, or one plus it when `centred`.
fn gain(weight: &Tensor, centred: bool) -> Result<Tensor> {
    let weight = weight.to_dtype(DType::F32)?;

    if centred {
        Ok((weight + 1.0)?)
    } else {
        Ok(weight)
    }
}

/// RMS normalization of the rows of `x` with the per-channel scale `weight`:
/// `x · rsqrt(mean(x²) + eps) · gain`, where the gain is the weight, or one plus it when the
/// checkpoint stores it zero-centred (`centred`).
///
/// `weight` is one vector of the row width, or `groups` of them one after another: row `i` of
/// `x` is then scaled by gain row `i mod groups`, so the rows are whole groups (the streams of
/// a hyper-connected residual, each normalized with its own gain).
///
/// The result has `x`'s shape and `output` elements: `x`'s own type, or a narrower activation
/// type that the rows reading the result are computed in, in which case the normalization
/// narrows as it writes (`weighted_rms_norm`) and rounds once.
///
/// # Errors
///
/// When `weight` is not whole vectors of `x`'s row width whose count divides the rows, a
/// zero-centred or grouped gain is asked with a narrowing output (no kernel reads both), or the
/// operator refuses its arguments.
pub fn rms_norm(
    x: &Tensor,
    weight: &Tensor,
    eps: f32,
    centred: bool,
    output: DType,
) -> Result<Tensor> {
    const OWNER: &str = RmsNormCall::OWNER;

    let width = columns(OWNER, x)?;
    let row_count = x.elem_count() / width as usize;
    let groups = match weight.dims() {
        &[gain] if gain > 0 && gain.is_multiple_of(width as usize) => gain / width as usize,
        _ => 0,
    };
    if groups == 0 || !row_count.is_multiple_of(groups) {
        return Err(Error::shape(
            OWNER,
            format!(
                "the weight is {:?}, and {row_count} rows of {width} elements take whole \
                 vectors of {width} whose count divides the rows",
                weight.dims()
            ),
        ));
    }
    if (centred || groups > 1) && output != x.dtype() {
        return Err(Error::shape(
            OWNER,
            "a zero-centred or grouped gain narrows no output type".to_owned(),
        ));
    }

    compute(RmsNormCall {
        x,
        weight,
        eps,
        centred,
        groups,
        output,
    })
}

/// A checked call of [`rms_norm`]: `weight` holds `groups` gain rows.
struct RmsNormCall<'t> {
    x: &'t Tensor,
    weight: &'t Tensor,
    eps: f32,
    centred: bool,
    groups: usize,
    output: DType,
}

impl RmsNormCall<'_> {
    const OWNER: &'static str = "rms_norm";
}

impl Fused for RmsNormCall<'_> {
    type Output = Tensor;

    fn device(&self) -> &Device {
        self.x.device()
    }

    fn cpu(self) -> Result<Tensor> {
        let Self {
            x, weight, groups, ..
        } = self;
        let normalized = rms_scaled(&x.to_dtype(DType::F32)?, self.eps)?;
        let gain = gain(weight, self.centred)?;
        if groups == 1 {
            return Ok(normalized.broadcast_mul(&gain)?.to_dtype(self.output)?);
        }

        // Row `i` reads gain row `i mod groups`.
        let width = gain.elem_count() / groups;
        let scaled = normalized
            .reshape((x.elem_count() / width / groups, groups, width))?
            .broadcast_mul(&gain.reshape((groups, width))?)?;
        Ok(scaled.reshape(x.shape())?.to_dtype(self.output)?)
    }

    fn launch(self) -> Result<Tensor> {
        let Self { x, weight, .. } = self;
        let rows = as_rows(Self::OWNER, x)?;
        let out = ops::empty(rows.shape(), self.output)?;

        // The gain's row count is the weight's: `groups` rows of the row width.
        if self.output == x.dtype() {
            ops::call::<RmsNorm>(RmsNormArgs {
                x: ops::operand(&rows)?,
                weight: ops::operand(weight)?,
                out: ops::operand(&out)?,
                eps: self.eps,
                centred: self.centred,
            })?;
        } else {
            ops::call::<WeightedRmsNorm>(WeightedRmsNormArgs {
                x: ops::operand(&rows)?,
                weight: ops::operand(weight)?,
                out: ops::operand(&out)?,
                eps: self.eps,
                partials: None,
            })?;
        }
        like_rows(out, x)
    }
}

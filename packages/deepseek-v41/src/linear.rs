//! A linear map whose weight the checkpoint stores in E4M3 with one E8M0 scale a 32 × 32 block
//! (`<name>.weight`, `<name>.scale`), or in BF16: the reference's `Linear`.
//!
//! An E4M3 map multiplies already-quantized E4M3 activations (per 32 channels at a power-of-two
//! scale) by the block-scaled weight via MXFP8 tensor-core products; a BF16 map delegates to the
//! base's cuBLASLt `Gemm` operator with FP32 accumulation.

use uniserve::compute::collective;
use uniserve::ops::{Gemm, GemmArgs};
use uniserve::prelude::*;

use crate::kernels::{
    Bf16Linear, Bf16LinearArgs, BlockLinear, BlockLinearArgs, Quantize, QuantizeArgs,
};

/// Quantizes `x` `[rows, width]` BF16 to E4M3 codes `[rows, width]` and E8M0 exponent scales
/// `[rows, width / 32]` U8, once per shared activation tensor.
pub fn quantize(x: &Tensor) -> Result<(Tensor, Tensor)> {
    let (rows, width) = (x.len(), x.width());
    let mut codes = Tensor::temporary(&[rows, width], DType::Fp8);
    let mut scales = Tensor::temporary(&[rows, width / 32], DType::U8);

    call::<Quantize>(QuantizeArgs {
        x,
        codes: &mut codes,
        scales: &mut scales,
    })?;
    Ok((codes, scales))
}

/// A linear map on one rank.
pub struct BlockScaled {
    /// `[out_features, in_features]` E4M3 or BF16, as this rank holds it.
    weight: Tensor,
    /// `[out / 32, in / 32]` E8M0 for an E4M3 weight.
    scale: Option<Tensor>,
    /// Whether the output is this rank's partial sum, which the group adds.
    reduces: bool,
}

impl BlockScaled {
    /// The map at `weights`, sharded as `parallel` states.
    pub fn new(weights: Weights<'_>, parallel: Parallel) -> Result<Self> {
        let weight = weights.at("weight").tensor(parallel)?;
        let scale = match weight.dtype() {
            DType::Fp8 => Some(weights.at("scale").tensor(parallel)?),
            _ => None,
        };

        Ok(Self {
            weight,
            scale,
            reduces: matches!(parallel, Parallel::Row(split) if split.parts > 1),
        })
    }

    /// The map of `weight` and its `scale`, read by the caller, whole on this rank.
    pub fn from_parts(weight: Tensor, scale: Option<Tensor>) -> Self {
        Self {
            weight,
            scale,
            reduces: false,
        }
    }

    /// The output features on this rank.
    pub fn features(&self) -> usize {
        self.weight.len()
    }

    /// Local `x · weightᵀ` over `groups` groups without tensor-parallel reduction.
    pub fn local(&self, x: &Tensor, groups: usize, dtype: DType) -> Result<Tensor> {
        if let Some(scale) = &self.scale {
            let (codes, a_scale) = quantize(x)?;
            return self.local_quantized(&codes, &a_scale, scale, groups, dtype);
        }

        // Plain BF16 weights: FP32-output projections (`gate`, `compressor`, row-parallel `wo_b`,
        // LM `head`) write FP32 directly via `Bf16Linear` without intermediate BF16 rounding;
        // BF16-output projections (`weights_proj`) delegate to the base's cuBLASLt `Gemm`.
        if groups != 1 {
            return Err(Error::new(format!(
                "grouped BF16 linear over {groups} groups is unsupported"
            )));
        }
        if dtype == DType::F32 {
            let mut out = Tensor::temporary(&[x.len(), self.features()], DType::F32);
            call::<Bf16Linear>(Bf16LinearArgs {
                x,
                weight: &self.weight,
                out: &mut out,
            })?;
            return Ok(out);
        }
        let mut out = Tensor::temporary(&[x.len(), self.features()], x.dtype());
        call::<Gemm>(GemmArgs {
            x,
            weight: &self.weight,
            out: &mut out,
        })?;
        match dtype == out.dtype() {
            true => Ok(out),
            false => out.to_dtype(dtype),
        }
    }

    /// Local E4M3 `codes · weightᵀ` over `groups` groups using pre-quantized activations.
    pub fn forward_quantized(
        &self,
        codes: &Tensor,
        a_scale: &Tensor,
        groups: usize,
        dtype: DType,
    ) -> Result<Tensor> {
        let Some(scale) = &self.scale else {
            return Err(Error::new(
                "forward_quantized called on a non-FP8 BlockScaled linear",
            ));
        };
        let mut out = self.local_quantized(codes, a_scale, scale, groups, dtype)?;
        if self.reduces {
            collective::all_reduce(Axis::Tensor, &mut out)?;
        }
        Ok(out)
    }

    fn local_quantized(
        &self,
        codes: &Tensor,
        a_scale: &Tensor,
        scale: &Tensor,
        groups: usize,
        dtype: DType,
    ) -> Result<Tensor> {
        let mut out = Tensor::temporary(&[codes.len(), self.features()], dtype);
        call::<BlockLinear>(BlockLinearArgs {
            codes,
            a_scale,
            weight: &self.weight,
            scale,
            groups,
            out: &mut out,
        })?;
        Ok(out)
    }

    /// `x · weightᵀ` over `groups` groups (`x`'s columns and the weight's rows split in as
    /// many equal runs, each run of `x` multiplied by its run of the weight), `[rows,
    /// out_features]` in `dtype`; a row-parallel map's partial sums are reduced over the group
    /// in FP32 to match the reference's accumulation precision.
    pub fn grouped(&self, x: &Tensor, groups: usize, dtype: DType) -> Result<Tensor> {
        if !self.reduces {
            return self.local(x, groups, dtype);
        }
        let mut out = self.local(x, groups, DType::F32)?;
        collective::all_reduce(Axis::Tensor, &mut out)?;
        match dtype == DType::F32 {
            true => Ok(out),
            false => out.to_dtype(dtype),
        }
    }

    /// `x · weightᵀ` in `dtype`.
    pub fn forward(&self, x: &Tensor, dtype: DType) -> Result<Tensor> {
        self.grouped(x, 1, dtype)
    }
}

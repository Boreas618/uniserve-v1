//! A linear map whose weight the checkpoint stores in E4M3 with one E8M0 scale a 128 × 128
//! block (`<name>.weight`, `<name>.scale`), or in BF16: the reference's `Linear`.
//!
//! An E4M3 map quantizes each row's activations to E4M3 per 128 at a power-of-two scale and
//! multiplies the codes, as the reference's `act_quant` and `fp8_gemm` do; a BF16 map computes
//! in BF16 with FP32 accumulation, its output in the element type the caller asks for.

use uniserve::compute::collective;
use uniserve::prelude::*;

use crate::kernels::{BlockLinear, BlockLinearArgs, run};

/// A linear map on one rank.
pub struct BlockScaled {
    /// `[out_features, in_features]` E4M3 or BF16, as this rank holds it.
    weight: Tensor,
    /// `[out / 128, in / 128]` E8M0 for an E4M3 weight; the weight itself otherwise, unread.
    scale: Option<Tensor>,
    /// Whether the activations are quantized: off for a map the reference computes in BF16
    /// from a weight stored in E4M3 (`wo_a`).
    quantize: bool,
    /// Whether the output is this rank's partial sum, which the group adds in FP32.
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
            quantize: true,
            reduces: matches!(parallel, Parallel::Row(split) if split.parts > 1),
        })
    }

    /// The map of `weight` and its `scale`, read by the caller.
    pub fn from_parts(weight: Tensor, scale: Option<Tensor>) -> Self {
        Self {
            weight,
            scale,
            quantize: true,
            reduces: false,
        }
    }

    /// The same map computed in BF16 from its decoded weight.
    pub fn decoded(self) -> Self {
        Self {
            quantize: false,
            ..self
        }
    }

    /// The weight, as this rank holds it.
    pub fn weight(&self) -> &Tensor {
        &self.weight
    }

    /// The output features on this rank.
    pub fn features(&self) -> usize {
        self.weight.len()
    }

    /// `x · weightᵀ` over `groups` groups (`x`'s columns and the weight's rows split in as
    /// many equal runs, each run of `x` multiplied by its run of the weight), `[rows,
    /// out_features]` in `dtype`; a row-parallel map's partial sums are added over the group
    /// in FP32 first.
    pub fn grouped(&self, x: &Tensor, groups: usize, dtype: DType) -> Result<Tensor> {
        let product = match self.reduces {
            true => DType::F32,
            false => dtype,
        };
        let mut out = Tensor::temporary(&[x.len(), self.features()], product);

        run::<BlockLinear>(BlockLinearArgs {
            x,
            weight: &self.weight,
            scale: self.scale.as_ref().unwrap_or(&self.weight),
            groups,
            quantize: usize::from(self.quantize),
            out: &mut out,
        })?;
        if !self.reduces {
            return Ok(out);
        }

        collective::all_reduce(&mut out)?;
        match dtype {
            DType::F32 => Ok(out),
            other => out.to_dtype(other),
        }
    }

    /// `x · weightᵀ` in `dtype`.
    pub fn forward(&self, x: &Tensor, dtype: DType) -> Result<Tensor> {
        self.grouped(x, 1, dtype)
    }
}

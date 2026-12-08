//! RMS normalization layer, standalone or fused with residual addition and collective ops.

use hlse::Result;
use hlse::checkpoint::Weights;
use hlse::kernel::call;
use hlse::mesh::{Axis, Parallel};
use hlse::tensor::Tensor;

use super::linear::Partial;
use crate::ops::{
    AddRmsNorm, AddRmsNormArgs, AllGatherRmsNorm, AllGatherRmsNormArgs, AllReduceAddRmsNorm,
    AllReduceAddRmsNormArgs, RmsNorm as RmsNormOp, RmsNormArgs,
};

/// RMS normalization over `width` features, alone or fused with residual addition.
pub struct RmsNorm {
    weight: Tensor,
    eps: f32,
    centred: bool,
}

impl RmsNorm {
    /// RMS normalization over `width` features with gain `weight`.
    pub fn new(weights: Weights<'_>, width: usize, eps: f32) -> Result<Self> {
        Ok(Self {
            weight: weights.at("weight").tensor(&[width], Parallel::None)?,
            eps,
            centred: false,
        })
    }

    /// Zero-centred RMS normalization over `width` features (`1 + weight`).
    pub fn centred(weights: Weights<'_>, width: usize, eps: f32) -> Result<Self> {
        Ok(Self {
            centred: true,
            ..Self::new(weights, width, eps)?
        })
    }

    /// Returns normalized `x`.
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let mut out = x.like();

        call::<RmsNormOp>(RmsNormArgs {
            x,
            weight: &self.weight,
            eps: self.eps,
            centred: self.centred,
            out: &mut out,
        })?;

        Ok(out)
    }

    /// Gathers each rank's `[rows, block]` column shard along `axis` into `[rows, ranks * block]`
    /// and returns its RMS-normalized output in one fused collective operation.
    pub fn gather_forward(&self, axis: Axis, local: &Tensor, ranks: usize) -> Result<Tensor> {
        let rows = local.len();
        let block = local.width();
        if ranks <= 1 || rows == 0 {
            return self.forward(local);
        }
        let mut out = Tensor::temporary(&[rows, ranks * block], local.dtype());
        call::<AllGatherRmsNorm>(AllGatherRmsNormArgs {
            axis: axis.code() as usize,
            x: local,
            weight: &self.weight,
            eps: self.eps,
            centred: self.centred,
            out: &mut out,
        })?;
        Ok(out)
    }

    /// Adds the sum `x` into `residual`, the stream, and returns the normalized stream. A
    /// partial sum is reduced inside the same kernel (an all-reduce fused with the residual add
    /// and the norm): the stream every rank holds whole gains the whole sum.
    pub fn add(&self, mut x: Partial, residual: &mut Tensor) -> Result<Tensor> {
        let mut out = x.addend.like();

        match x.over {
            None => call::<AddRmsNorm>(AddRmsNormArgs {
                x: &x.addend,
                residual,
                weight: &self.weight,
                eps: self.eps,
                centred: self.centred,
                out: &mut out,
            })?,
            Some(axis) => call::<AllReduceAddRmsNorm>(AllReduceAddRmsNormArgs {
                axis: axis.code() as usize,
                x: &mut x.addend,
                residual,
                weight: &self.weight,
                eps: self.eps,
                centred: self.centred,
                out: &mut out,
            })?,
        }

        Ok(out)
    }

    pub fn weight(&self) -> &Tensor {
        &self.weight
    }

    pub fn eps(&self) -> f32 {
        self.eps
    }

    pub fn is_centred(&self) -> bool {
        self.centred
    }
}

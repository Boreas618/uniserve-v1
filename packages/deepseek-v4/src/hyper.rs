//! Hyper-connections: a token carries `hc` streams of the hidden width between blocks, which
//! each block reads through a learned weighted sum and writes back through a learned spread
//! (`Block.hc_pre`, `Block.hc_post` and `ParallelHead.hc_head` of the reference).
//!
//! ```text
//! mixes        = (flatten(h) · fnᵀ) · rsqrt(mean(flatten(h)²) + eps)       FP32
//! pre, post    = sigmoid(mixes · scale + base) + eps,  2 · sigmoid(·)
//! comb         = sinkhorn(softmax(mixes · scale + base))                    hc × hc
//! x            = Σ_i pre_i · h_i;   block output f
//! h'_j         = post_j · f + Σ_i comb[i, j] · h_i
//! ```

use uniserve::prelude::*;

use crate::kernels::{
    HcExpand, HcExpandArgs, HcHead, HcHeadArgs, HcMix, HcMixArgs, HcPost, HcPostArgs, HcReduce,
    HcReduceArgs, HcWeights, HcWeightsArgs,
};

/// The weights of one hyper-connection: its mixing projection, scales and biases.
pub struct Connection {
    /// `[mixes, hc · hidden]` FP32.
    weight: Tensor,
    /// `[3]`, or `[1]` for the head's.
    scale: Tensor,
    /// `[mixes]`.
    base: Tensor,
}

impl Connection {
    /// The connection whose tensors are `<prefix>_fn`, `<prefix>_scale` and `<prefix>_base`
    /// at `weights` (`hc_attn`, `hc_ffn` of a block, `hc_head` of the model).
    pub fn new(weights: &Weights<'_>, prefix: &str) -> Result<Self> {
        let tensor = |suffix: &str| {
            weights
                .at(format!("{prefix}_{suffix}"))
                .tensor(Parallel::None)
        };

        Ok(Self {
            weight: tensor("fn")?,
            scale: tensor("scale")?,
            base: tensor("base")?,
        })
    }

    /// The mixes of `h` `[tokens, hc, hidden]`: `[tokens, mixes]` FP32.
    fn mixes(&self, h: &Tensor, eps: f32) -> Result<Tensor> {
        let mut mixes = Tensor::temporary(&[h.len(), self.weight.len()], DType::F32);

        call::<HcMix>(HcMixArgs {
            x: h,
            weight: &self.weight,
            eps,
            out: &mut mixes,
        })?;
        Ok(mixes)
    }
}

/// What a block's read of the streams leaves for its write: each token's `pre`, `post` and
/// `comb`, FP32 `[tokens, (2 + hc) · hc]`.
pub struct Spread {
    weights: Tensor,
}

/// The hyper-connection parameters every connection shares.
#[derive(Clone, Copy)]
pub struct Streams {
    pub hc: usize,
    pub iterations: usize,
    /// The variance floor of the mixes' normalization.
    pub norm_eps: f32,
    /// The floor of the Sinkhorn normalization and of `pre`.
    pub eps: f32,
}

impl Streams {
    /// The streams of the embeddings `x` `[tokens, hidden]`: each a copy of the row.
    pub fn expand(&self, x: &Tensor) -> Result<Tensor> {
        let mut h = Tensor::temporary(&[x.len(), self.hc, x.width()], x.dtype());

        call::<HcExpand>(HcExpandArgs { x, out: &mut h })?;
        Ok(h)
    }

    /// A block's input from the streams `h` `[tokens, hc, hidden]` through `connection`: `[tokens,
    /// hidden]` BF16, and the spread its output is written back with.
    pub fn read(&self, connection: &Connection, h: &Tensor) -> Result<(Tensor, Spread)> {
        let tokens = h.len();
        let mixes = connection.mixes(h, self.norm_eps)?;
        let mut weights = mixes.like();
        call::<HcWeights>(HcWeightsArgs {
            mixes: &mixes,
            scale: &connection.scale,
            base: &connection.base,
            iterations: self.iterations,
            eps: self.eps,
            out: &mut weights,
        })?;
        drop(mixes);

        let mut x = Tensor::temporary(&[tokens, h.width()], h.dtype());
        call::<HcReduce>(HcReduceArgs {
            weights: &weights,
            x: h,
            out: &mut x,
        })?;
        Ok((x, Spread { weights }))
    }

    /// The streams after a block whose output is `f` `[tokens, hidden]`, from the streams `h`
    /// it read.
    pub fn write(&self, f: &Tensor, h: &Tensor, spread: Spread) -> Result<Tensor> {
        let mut out = h.like();

        call::<HcPost>(HcPostArgs {
            f,
            residual: h,
            weights: &spread.weights,
            out: &mut out,
        })?;
        Ok(out)
    }

    /// The head's reduction of the streams `h` `[rows, hc, hidden]` through `connection`:
    /// `[rows, hidden]` BF16.
    pub fn head(&self, connection: &Connection, h: &Tensor) -> Result<Tensor> {
        let mixes = connection.mixes(h, self.norm_eps)?;
        let mut x = Tensor::temporary(&[h.len(), h.width()], h.dtype());

        call::<HcHead>(HcHeadArgs {
            mixes: &mixes,
            scale: &connection.scale,
            base: &connection.base,
            x: h,
            eps: self.eps,
            out: &mut x,
        })?;
        Ok(x)
    }
}

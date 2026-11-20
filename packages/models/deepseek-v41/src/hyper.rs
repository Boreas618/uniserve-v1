//! Hyper-connections: a token carries `hc` streams of the hidden width between blocks, which
//! each sublayer reads through a learned weighted sum and writes back through a learned spread
//! (`Block.hc_mixes`, `hc_pre` and `hc_post` of the reference).
//!
//! ```text
//! mixes        = (flatten(h) · fnᵀ) · rsqrt(mean(flatten(h)²) + eps)       FP32
//! pre, post    = sigmoid(mixes · scale + base) + eps,  2 · sigmoid(·)
//! comb         = sinkhorn(softmax(mixes · scale + base))                    hc × hc
//! x            = Σ_i pre'_i · h_i;   sublayer output f
//! h'_j         = post_j · f + Σ_i comb[i, j] · h_i
//! ```
//!
//! Shares [`HyperStreams`] and [`SinkhornConfig`] with [`layers::nn`] while dispatching
//! DeepSeek-V4.1's custom Blackwell `sm_100a` fused Sinkhorn/RMSNorm/MXFP8 kernels.

use layers::nn::{HyperStreams, RmsNorm, SinkhornConfig};
use layers::prelude::*;

use crate::kernels::{
    HcExpand, HcExpandArgs, HcPost, HcPostArgs, HcPostReduceNormQuant, HcPostReduceNormQuantArgs,
    HcReduce, HcReduceArgs, HcReduceNormQuant, HcReduceNormQuantArgs, HcSpread, HcSpreadArgs,
    HcSpreadBf16, HcSpreadBf16Args,
};
use crate::linear::quantize;

/// The weights of one hyper-connection: its mixing projection, scales and biases.
pub struct Connection {
    /// `[mixes, hc · hidden]` BF16 (pre-cast once at load to halve HBM reads).
    weight: Tensor,
    /// `[3]`.
    scale: Tensor,
    /// `[mixes]`.
    base: Tensor,
}

impl Connection {
    /// The connection whose tensors are `<prefix>_fn`, `<prefix>_scale` and `<prefix>_base`
    /// at `weights` (`hc_attn`, `hc_ffn` of a block).
    pub fn new(weights: &Weights<'_>, prefix: &str, hc: usize, hidden: usize) -> Result<Self> {
        let layout = HyperStreams::new(hc, hidden);
        let mixes = layout.sinkhorn_mixes();
        let f32_weights = weights.with_dtype(DType::F32);
        let tensor = |suffix: &str, shape: &[usize]| {
            f32_weights
                .at(format!("{prefix}_{suffix}"))
                .tensor(shape, Parallel::None)
        };

        Ok(Self {
            weight: tensor("fn", &[mixes, layout.width()])?.to_dtype(DType::Bf16)?,
            scale: tensor("scale", &[3])?,
            base: tensor("base", &[mixes])?,
        })
    }
}

/// A connection's weights for a token's streams: `pre`, `post` and `comb`, FP32 `[tokens, (2 +
/// hc) · hc]`.
pub struct Spread {
    weights: Tensor,
}

/// Pre-normalized BF16 sublayer input alongside its per-32 MXFP8 `(codes, scales)`.
pub type NormQuant = (Tensor, Tensor, Tensor);

/// DeepSeek-V4.1's Sinkhorn hyper-connection stream executor over [`SinkhornConfig`].
#[derive(Clone, Copy)]
pub struct Streams {
    config: SinkhornConfig,
}

impl Streams {
    /// Constructs a stream executor from shared [`SinkhornConfig`] parameters.
    pub const fn new(config: SinkhornConfig) -> Self {
        Self { config }
    }

    /// The streams of the embeddings `x` `[tokens, hidden]`: each a copy of the row.
    pub fn expand(&self, x: &Tensor) -> Result<Tensor> {
        let mut h = Tensor::temporary(
            &[x.len(), self.config.streams.streams, x.width()],
            x.dtype(),
        );

        call::<HcExpand>(HcExpandArgs { x, out: &mut h })?;
        Ok(h)
    }

    /// The weights `connection` computes from the streams `h` `[tokens, hc, hidden]`.
    pub fn spread(&self, connection: &Connection, h: &Tensor) -> Result<Spread> {
        let mut weights = Tensor::temporary(&[h.len(), connection.weight.len()], DType::F32);
        if connection.weight.dtype() == DType::Bf16 {
            call::<HcSpreadBf16>(HcSpreadBf16Args {
                x: h,
                weight: &connection.weight,
                scale: &connection.scale,
                base: &connection.base,
                iterations: self.config.iterations,
                norm_eps: self.config.norm_eps,
                eps: self.config.eps,
                out: &mut weights,
            })?;
        } else {
            call::<HcSpread>(HcSpreadArgs {
                x: h,
                weight: &connection.weight,
                scale: &connection.scale,
                base: &connection.base,
                iterations: self.config.iterations,
                norm_eps: self.config.norm_eps,
                eps: self.config.eps,
                out: &mut weights,
            })?;
        }
        Ok(Spread { weights })
    }

    /// A sublayer's input from the streams `h` `[tokens, hc, hidden]`, weighted by `pre`'s
    /// `pre`, or the first stream for none: `[tokens, hidden]` BF16.
    pub fn read(&self, h: &Tensor, pre: Option<&Spread>) -> Result<Tensor> {
        let mut x = Tensor::temporary(&[h.len(), h.width()], h.dtype());

        call::<HcReduce>(HcReduceArgs {
            weights: pre.map_or(h, |spread| &spread.weights),
            x: h,
            first: usize::from(pre.is_none()),
            out: &mut x,
        })?;
        Ok(x)
    }

    /// Fused `hc_reduce + rms_norm + quantize`: computes both the BF16 normalized sublayer input
    /// `x` and its MXFP8 `(codes, scales)` in one Blackwell `sm_100a` kernel when `hc == 4` and
    /// `hidden == 5120`, falling back to separate calls otherwise.
    pub fn read_norm_quant(
        &self,
        h: &Tensor,
        pre: Option<&Spread>,
        norm: &RmsNorm,
    ) -> Result<(Tensor, Tensor, Tensor)> {
        let (tokens, width) = (h.len(), h.width());
        if self.config.streams.streams == 4 && width == 5120 && h.dtype() == DType::Bf16 {
            let mut x = Tensor::temporary(&[tokens, width], DType::Bf16);
            let mut codes = Tensor::temporary(&[tokens, width], DType::Fp8);
            let mut scales = Tensor::temporary(&[tokens, width / 32], DType::U8);
            call::<HcReduceNormQuant>(HcReduceNormQuantArgs {
                h,
                weights: pre.map_or(h, |spread| &spread.weights),
                gamma: norm.weight(),
                first: usize::from(pre.is_none()),
                eps: norm.eps(),
                x_out: &mut x,
                codes: &mut codes,
                scales: &mut scales,
            })?;
            return Ok((x, codes, scales));
        }

        let reduced = self.read(h, pre)?;
        let x = norm.forward(&reduced)?;
        let (codes, scales) = quantize(&x)?;
        Ok((x, codes, scales))
    }

    /// The streams after a sublayer whose output is `f` `[tokens, hidden]`, from the streams `h`
    /// it read and the spread its connection computed from them. Accepts either BF16 or FP32 `f`
    /// (fusing `cast(F32 -> BF16) + hc_post` when `f` is FP32 from `all_reduce`).
    pub fn write(&self, f: &Tensor, h: &Tensor, spread: &Spread) -> Result<Tensor> {
        let mut out = h.like();

        call::<HcPost>(HcPostArgs {
            f,
            residual: h,
            weights: &spread.weights,
            out: &mut out,
        })?;
        Ok(out)
    }

    /// Fused `hc_post + hc_reduce + rms_norm + quantize`: updates the hyper-connection streams
    /// `h_out` from `(f, h, spread)` and immediately computes the next sublayer's BF16 normalized
    /// input `x` and MXFP8 `(codes, scales)` in one Blackwell `sm_100a` kernel when `hc == 4`,
    /// `hidden == 5120`, and `f` is BF16.
    pub fn write_and_read_norm_quant(
        &self,
        f: &Tensor,
        h: &Tensor,
        spread: &Spread,
        norm: &RmsNorm,
    ) -> Result<(Tensor, Tensor, Tensor, Tensor)> {
        let (tokens, width) = (h.len(), h.width());
        if self.config.streams.streams == 4
            && width == 5120
            && f.dtype() == DType::Bf16
            && h.dtype() == DType::Bf16
        {
            let mut h_out = h.like();
            let mut x_out = Tensor::temporary(&[tokens, width], DType::Bf16);
            let mut codes = Tensor::temporary(&[tokens, width], DType::Fp8);
            let mut scales = Tensor::temporary(&[tokens, width / 32], DType::U8);
            call::<HcPostReduceNormQuant>(HcPostReduceNormQuantArgs {
                f,
                residual: h,
                weights: &spread.weights,
                gamma: norm.weight(),
                eps: norm.eps(),
                h_out: &mut h_out,
                x_out: &mut x_out,
                codes: &mut codes,
                scales: &mut scales,
            })?;
            return Ok((h_out, x_out, codes, scales));
        }

        let h_out = self.write(f, h, spread)?;
        let (x_out, codes, scales) = self.read_norm_quant(&h_out, Some(spread), norm)?;
        Ok((h_out, x_out, codes, scales))
    }
}

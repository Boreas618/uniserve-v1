//! Hyper-connected multi-stream residual layers and stream-layout helpers.
//!
//! Models with hyper-connected residuals carry `C` residual streams of width `H` across blocks.
//! This module provides:
//! - [`HyperStreams`]: shared stream dimensions and flat stream expansion/combine helpers;
//! - [`SinkhornConfig`]: shared configuration for Sinkhorn-Knopp doubly-stochastic stream mixers;
//! - [`HyperConnection`]: the `layers`-native gated hyper-connection (per-stream zero-centred
//!   RMSNorm, low-rank gated mixing, and deferred per-stream injection);
//! - [`centred_rms_norm`]: zero-centred RMS normalization (`(1 + weight)`) over contiguous rows.

use evoserve::Result;
use evoserve::checkpoint::Weights;
use evoserve::kernel::call;
use evoserve::mesh::Parallel;
use evoserve::tensor::{DType, Tensor};

use super::layers::{Linear, RmsNorm};
use evoserve::primitives::Unary;

use crate::quantization::Quantization;
use crate::ops::{RmsNorm as RmsNormOp, RmsNormArgs, TensorExt, concat};

/// Normalizes each row of `x` (`[rows, width]`) by zero-centred `gain` (`1 + gain`).
pub fn centred_rms_norm(x: &Tensor, gain: &Tensor, eps: f32) -> Result<Tensor> {
    let mut out = x.like();
    call::<RmsNormOp>(RmsNormArgs {
        x,
        weight: gain,
        eps,
        centred: true,
        out: &mut out,
    })?;
    Ok(out)
}

/// Dimensions of a multi-stream hyper-connected residual carrying `streams` streams of `hidden`
/// features.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HyperStreams {
    /// Number of parallel residual streams (`C` / `hc`).
    pub streams: usize,
    /// Feature width of one stream (`H`).
    pub hidden: usize,
}

impl HyperStreams {
    /// Stream descriptor for `streams` parallel streams of width `hidden`.
    pub const fn new(streams: usize, hidden: usize) -> Self {
        Self { streams, hidden }
    }

    /// Flattened feature width `streams * hidden`.
    pub const fn width(self) -> usize {
        self.streams * self.hidden
    }

    /// Number of Sinkhorn mixing scalars `(2 + streams) * streams` (`pre`, `post`, and
    /// `streams × streams` doubly-stochastic `comb`).
    pub const fn sinkhorn_mixes(self) -> usize {
        (2 + self.streams) * self.streams
    }

    /// Recovers `streams` from a Sinkhorn mixing width `mixes == (2 + streams) * streams`.
    pub fn from_sinkhorn_mixes(mixes: usize) -> usize {
        (1..=mixes).find(|hc| (2 + hc) * hc == mixes).unwrap_or(1)
    }

    /// Expands `[tokens, hidden]` into `[tokens, streams * hidden]` by repeating `x` across
    /// every stream.
    pub fn expand_flat(self, x: &Tensor) -> Result<Tensor> {
        concat(&vec![x; self.streams], 1)
    }
}

/// Shared parameters of a Sinkhorn-Knopp hyper-connection stack.
#[derive(Clone, Copy, Debug)]
pub struct SinkhornConfig {
    /// Residual stream count and hidden width.
    pub streams: HyperStreams,
    /// Sinkhorn-Knopp normalization iterations for the doubly-stochastic `comb` matrix.
    pub iterations: usize,
    /// Variance floor of the stream-vector normalization before mixing projection.
    pub norm_eps: f32,
    /// Positive floor applied during Sinkhorn normalization and `pre` gating.
    pub eps: f32,
}

/// A gated hyper-connection reading and writing `C` residual streams packed as `[tokens, C · H]`.
///
/// ```text
/// norm      Sn_c = S_c · rsqrt(mean_H(S_c²) + eps) · (1 + w_c)             one gain row a stream
/// mix       d = Sn · downᵀ            [tokens, rank]
///           r = Sn · injectᵀ          [tokens, C]        the block's combine logits
///           g = silu(d / C) · upᵀ     [tokens, C · H]
///           h = mean_c(sigmoid(g_c) ⊙ Sn_c)              the block's input
/// combine   S'_c = S_c + y ⊙ 2 · sigmoid(r_c / C)        y the block's output
/// ```
///
/// Each line is computed in FP32 and rounded once into the activations' type where it stores a
/// tensor. A block's combine is deferred into the next read: [`HyperConnection::forward`] takes
/// the streams a block read with that block's output and logits, folds them, and normalizes and
/// mixes the folded streams.
pub struct HyperConnection {
    /// `[C · H]`: the zero-centred gain of the per-stream norm, one row of `H` a stream.
    hc_norm: RmsNorm,
    /// `input_mix_weight_down`, with `block_inject_weight` stacked under it when the module
    /// writes: `[rank (+ C), C · H]`, one product for the gate's input and the combine logits.
    input_mix_weight_down: Linear,
    /// `input_mix_weight_up`: `[C · H, rank]`.
    input_mix_weight_up: Linear,
    /// Stream count and per-stream width, and the rank of the gate.
    streams: HyperStreams,
    rank: usize,
    /// Whether the module states combine logits; a module that only reads the streams out (the
    /// terminal mixers) states none.
    injects: bool,
}

impl HyperConnection {
    /// The hyper-connection at `weights` of `streams` streams of `hidden` with a gate of rank
    /// `rank`: `hc_norm`, `input_mix_weight_down`, `input_mix_weight_up` and, when `injects`,
    /// `block_inject_weight`.
    pub fn new(
        weights: Weights<'_>,
        quantization: &Quantization,
        (hidden, streams, rank): (usize, usize, usize),
        eps: f32,
        injects: bool,
    ) -> Result<Self> {
        let layout = HyperStreams::new(streams, hidden);
        let width = layout.width();
        let down = weights.at("input_mix_weight_down").at("weight");
        let input_mix_weight_down = match injects {
            true => Linear::from_weight(Weights::concat(
                &[rank + streams, width],
                &[
                    (down, &[]),
                    (weights.at("block_inject_weight").at("weight"), &[]),
                ],
            )?),
            false => Linear::from_weight(down.tensor(&[rank, width], Parallel::None)?),
        };

        Ok(Self {
            hc_norm: RmsNorm::centred(weights.at("hc_norm"), width, eps)?,
            input_mix_weight_down,
            input_mix_weight_up: Linear::new(
                weights.at("input_mix_weight_up"),
                quantization,
                rank,
                width,
                Parallel::None,
            )?,
            streams: layout,
            rank,
            injects,
        })
    }

    /// `streams`, `[tokens, C · H]`, with a block's `output`, `[tokens, H]`, added into every
    /// stream under the gain `2 · sigmoid(logits_c / C)` of its combine `logits`, `[tokens, C]`:
    /// `[tokens, C · H]` in the streams' element type.
    pub fn combine(
        streams: &Tensor,
        output: &Tensor,
        logits: &Tensor,
        count: usize,
    ) -> Result<Tensor> {
        let (tokens, width) = (streams.len(), streams.width());
        let hidden = width / count;
        let dtype = streams.dtype();

        let wide = streams
            .to_dtype(DType::F32)?
            .reshape(&[tokens, count, hidden])?;
        let update = output.to_dtype(DType::F32)?.reshape(&[tokens, 1, hidden])?;

        // The gain of stream `c` is twice the sigmoid of its logit over the stream count.
        let gain = logits
            .to_dtype(DType::F32)?
            .affine(1.0 / count as f32, 0.0)?
            .unary(Unary::Sigmoid)?
            .affine(2.0, 0.0)?;
        let update = update.broadcast_mul(&gain.reshape(&[tokens, count, 1])?)?;

        wide.broadcast_add(&update)?
            .to_dtype(dtype)?
            .reshape(&[tokens, width])
    }

    /// The streams normalized, each with its own gain: `[tokens, C · H]`.
    pub fn norm(&self, streams: &Tensor) -> Result<Tensor> {
        let (tokens, width) = (streams.len(), streams.width());

        // One row a stream, so stream `c` of every token reads gain row `c`.
        let rows = streams.reshape(&[tokens * self.streams.streams, self.streams.hidden])?;
        self.hc_norm.forward(&rows)?.reshape(&[tokens, width])
    }

    /// The block input mixed from the `normalized` streams, `[tokens, H]`, and the block's
    /// combine logits, `[tokens, C]`, when the module states them.
    pub fn mix(&self, normalized: &Tensor) -> Result<(Tensor, Option<Tensor>)> {
        let tokens = normalized.len();
        let dtype = normalized.dtype();
        let (streams, hidden) = (self.streams.streams, self.streams.hidden);

        // One product gives the gate's low-rank input and, beside it, the combine logits.
        let both = self.input_mix_weight_down.forward(normalized)?;
        let (low, logits) = match self.injects {
            true => (
                both.narrow(1, 0, self.rank)?,
                Some(both.narrow(1, self.rank, streams)?.contiguous()?),
            ),
            false => (both, None),
        };

        let low = low
            .to_dtype(DType::F32)?
            .affine(1.0 / streams as f32, 0.0)?
            .unary(Unary::Silu)?
            .to_dtype(dtype)?;
        let gate = self.input_mix_weight_up.forward(&low)?;
        drop(low);

        // The gated mean of the streams, accumulated in FP32.
        let opened = gate
            .to_dtype(DType::F32)?
            .unary(Unary::Sigmoid)?
            .reshape(&[tokens, streams, hidden])?;
        let wide = normalized
            .to_dtype(DType::F32)?
            .reshape(&[tokens, streams, hidden])?;
        let mixed = opened.broadcast_mul(&wide)?.mean(1)?.to_dtype(dtype)?;
        Ok((mixed, logits))
    }

    /// One read of the streams with the block before it folded in: `(streams, input, logits)`.
    /// `pending` is the output and the combine logits of the block that read `streams` last, or
    /// `None` for streams nothing is pending on.
    pub fn forward(
        &self,
        streams: Tensor,
        pending: Option<(Tensor, Tensor)>,
    ) -> Result<(Tensor, Tensor, Option<Tensor>)> {
        let streams = match pending {
            Some((output, logits)) => {
                Self::combine(&streams, &output, &logits, self.streams.streams)?
            }
            None => streams,
        };
        let (input, logits) = self.mix(&self.norm(&streams)?)?;

        Ok((streams, input, logits))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hyper_streams_sinkhorn_mixes_round_trip() {
        for streams in 1..=8 {
            let layout = HyperStreams::new(streams, 5120);
            let mixes = layout.sinkhorn_mixes();
            assert_eq!(HyperStreams::from_sinkhorn_mixes(mixes), streams);
        }
    }
}

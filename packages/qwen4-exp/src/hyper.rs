//! The gated hyper-connection: how a block reads and writes a residual of several streams
//! (vLLM's `Qwen4ExpHyperConnection`).
//!
//! The residual is `S`, `[tokens, C · H]`: `C` streams of the hidden width `H`. A block reads
//! one row of `H` mixed from the normalized streams and writes its output back into every
//! stream under a per-stream gain:
//!
//! ```text
//! norm      Sn_c = S_c · rsqrt(mean_H(S_c²) + eps) · (1 + w_c)             one gain row a stream
//! mix       d = Sn · downᵀ            [tokens, rank]
//!           r = Sn · injectᵀ          [tokens, C]        the block's combine logits
//!           g = silu(d / C) · upᵀ     [tokens, C · H]
//!           h = mean_c(sigmoid(g_c) ⊙ Sn_c)              the block's input
//! combine   S'_c = S_c + y ⊙ 2 · sigmoid(r_c / C)        y the block's output
//! ```
//!
//! Each line is computed in FP32 and rounded once into the activations' type where it stores a
//! tensor. A block's combine is deferred into the next read: [`HyperConnection::forward`] takes
//! the streams a block read with that block's output and logits, folds them, and normalizes and
//! mixes the folded streams.

use layers::nn::{Linear, RmsNorm};
use layers::ops::unary;
use layers::prelude::*;

/// A gated hyper-connection, its modules named as the checkpoint names them.
pub struct HyperConnection {
    /// `[C · H]`: the zero-centred gain of the per-stream norm, one row of `H` a stream.
    hc_norm: RmsNorm,
    /// `input_mix_weight_down`, with `block_inject_weight` stacked under it when the module
    /// writes: `[rank (+ C), C · H]`, one product for the gate's input and the combine logits.
    input_mix_weight_down: Linear,
    /// `input_mix_weight_up`: `[C · H, rank]`.
    input_mix_weight_up: Linear,
    /// The width of one stream, the streams, and the rank of the gate.
    hidden: usize,
    streams: usize,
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
        (hidden, streams, rank): (usize, usize, usize),
        eps: f32,
        injects: bool,
    ) -> Result<Self> {
        let width = streams * hidden;
        let down = weights.at("input_mix_weight_down").at("weight");
        let input_mix_weight_down = match injects {
            true => Linear::from_weight(
                Weights::concat(
                    &[rank + streams, width],
                    &[
                        (down, &[]),
                        (weights.at("block_inject_weight").at("weight"), &[]),
                    ],
                )?,
                Parallel::None,
            ),
            false => Linear::from_weight(down.tensor(&[rank, width], Parallel::None)?, Parallel::None),
        };

        Ok(Self {
            hc_norm: RmsNorm::centred(weights.at("hc_norm"), width, eps)?,
            input_mix_weight_down,
            input_mix_weight_up: Linear::new(
                weights.at("input_mix_weight_up"),
                rank,
                width,
                Parallel::None,
            )?,
            hidden,
            streams,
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
            .unary(unary::SIGMOID)?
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
        let rows = streams.reshape(&[tokens * self.streams, self.hidden])?;
        self.hc_norm.forward(&rows)?.reshape(&[tokens, width])
    }

    /// The block input mixed from the `normalized` streams, `[tokens, H]`, and the block's
    /// combine logits, `[tokens, C]`, when the module states them.
    pub fn mix(&self, normalized: &Tensor) -> Result<(Tensor, Option<Tensor>)> {
        let tokens = normalized.len();
        let dtype = normalized.dtype();
        let (streams, hidden) = (self.streams, self.hidden);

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
            .unary(unary::SILU)?
            .to_dtype(dtype)?;
        let gate = self.input_mix_weight_up.forward(&low)?;
        drop(low);

        // The gated mean of the streams, accumulated in FP32.
        let opened = gate
            .to_dtype(DType::F32)?
            .unary(unary::SIGMOID)?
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
            Some((output, logits)) => Self::combine(&streams, &output, &logits, self.streams)?,
            None => streams,
        };
        let (input, logits) = self.mix(&self.norm(&streams)?)?;

        Ok((streams, input, logits))
    }
}

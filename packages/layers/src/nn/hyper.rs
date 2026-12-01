//! Hyper-connected multi-stream residual layers and stream-layout helpers.
//!
//! Models with hyper-connected residuals carry `C` residual streams of width `H` across blocks.
//! This module provides:
//! - [`HyperStreams`]: shared stream dimensions and flat stream expansion/combine helpers;
//! - [`SinkhornConfig`]: shared configuration for Sinkhorn-Knopp doubly-stochastic stream mixers;
//! - [`HyperConnection`]: the `layers`-native gated hyper-connection (per-stream zero-centred
//!   RMSNorm, low-rank gated mixing, and deferred per-stream injection);
//! - [`centred_rms_norm`]: zero-centred RMS normalization (`(1 + weight)`) over contiguous rows.

use evoserve::checkpoint::Weights;
use evoserve::compute::{self, Arg, Grid, Source, Value};
use evoserve::kernel::call;
use evoserve::mesh::Parallel;
use evoserve::tensor::{DType, Tensor};
use evoserve::{Error, Result};

use super::layers::{Linear, RmsNorm};
use crate::ops::{RmsNorm as RmsNormOp, RmsNormArgs, TensorExt};
use crate::quantization::Quantization;

const HYPER_CUDA: Source = Source::Cuda {
    files: &[
        evoserve::kernel_file!("hyper_build.py", "hyper/hyper_build.py"),
        evoserve::kernel_file!("hyper.cu", "hyper/hyper.cu"),
    ],
    module: "hyper_build",
};

const HYPER_MIXER_CUDA: Source = Source::Cuda {
    files: &[
        evoserve::kernel_file!("build.py", "hyper/hyper_mixer_build.py"),
        evoserve::kernel_file!("hyper_mixer.cu", "hyper/hyper_mixer.cu"),
        evoserve::kernel_file!("hyper_mixer.h", "hyper/hyper_mixer.h"),
    ],
    module: "build",
};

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
    /// every stream in a single strided copy instead of `streams` per-slice copies.
    pub fn expand_flat(self, x: &Tensor) -> Result<Tensor> {
        let tokens = x.len();
        x.reshape(&[tokens, 1, self.hidden])?
            .broadcast_as(&[tokens, self.streams, self.hidden])?
            .contiguous()?
            .reshape(&[tokens, self.width()])
    }

    /// Adds `addend` (`[tokens, hidden]`) to every stream of `streams` (`[tokens, C * hidden]`)
    /// in FP32 and rounds once into `streams`'s element type.
    pub fn add_broadcast(self, streams: &Tensor, addend: &Tensor) -> Result<Tensor> {
        let tokens = addend.len();
        let dtype = streams.dtype();
        let kernel = match dtype {
            DType::Bf16 => "evoserve_hyper_add_broadcast_bf16",
            DType::F32 => "evoserve_hyper_add_broadcast_f32",
            other => {
                return Err(Error::new(format!(
                    "hyper_streams: unsupported stream dtype {other:?}, BF16 or FP32 expected"
                )));
            }
        };
        let streams = streams.contiguous()?;
        let addend = addend.contiguous()?;
        let width = self.width();
        let mut out = Tensor::temporary(&[tokens, width], dtype);
        let total = tokens * width;
        if total > 0 {
            let module = compute::module(HYPER_CUDA, &[("KERNEL", Value::Text(kernel))])?;
            compute::launch(
                &module,
                Grid::linear(total.div_ceil(256)),
                &mut [
                    Arg::Read(&streams),
                    Arg::Read(&addend),
                    Arg::Write(&mut out),
                    Arg::from(tokens),
                    Arg::from(self.streams),
                    Arg::from(self.hidden),
                ],
            )?;
        }
        Ok(out)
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
        let kernel = match dtype {
            DType::Bf16 => "evoserve_hyper_combine_bf16",
            DType::F32 => "evoserve_hyper_combine_f32",
            other => {
                return Err(Error::new(format!(
                    "hyper_connection: unsupported stream dtype {other:?}, BF16 or FP32 expected"
                )));
            }
        };

        let streams = streams.contiguous()?;
        let output = output.contiguous()?;
        let logits = logits.contiguous()?;
        let mut out = Tensor::temporary(&[tokens, width], dtype);
        if tokens > 0 {
            let module = compute::module(HYPER_CUDA, &[("KERNEL", Value::Text(kernel))])?;
            compute::launch(
                &module,
                Grid::linear(tokens * count),
                &mut [
                    Arg::Read(&streams),
                    Arg::Read(&output),
                    Arg::Read(&logits),
                    Arg::Write(&mut out),
                    Arg::from(tokens),
                    Arg::from(count),
                    Arg::from(hidden),
                ],
            )?;
        }
        Ok(out)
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
        let (low_kernel, mix_kernel) = match dtype {
            DType::Bf16 => (
                "evoserve_hyper_low_act_bf16",
                "evoserve_hyper_mix_gate_bf16",
            ),
            DType::F32 => ("evoserve_hyper_low_act_f32", "evoserve_hyper_mix_gate_f32"),
            other => {
                return Err(Error::new(format!(
                    "hyper_connection: unsupported stream dtype {other:?}, BF16 or FP32 expected"
                )));
            }
        };

        // One product gives the gate's low-rank input and, beside it, the combine logits.
        let both = self
            .input_mix_weight_down
            .forward(normalized)?
            .contiguous()?;
        let mut low = Tensor::temporary(&[tokens, self.rank], dtype);
        let mut logits_buf = Tensor::temporary(&[tokens, streams], dtype);
        if tokens > 0 {
            let module = compute::module(HYPER_CUDA, &[("KERNEL", Value::Text(low_kernel))])?;
            compute::launch(
                &module,
                Grid::linear(tokens),
                &mut [
                    Arg::Read(&both),
                    Arg::Write(&mut low),
                    Arg::Write(&mut logits_buf),
                    Arg::from(tokens),
                    Arg::from(self.rank),
                    Arg::from(streams),
                    Arg::from(usize::from(self.injects)),
                ],
            )?;
        }
        drop(both);
        let logits = self.injects.then_some(logits_buf);

        let gate = self.input_mix_weight_up.forward(&low)?.contiguous()?;
        drop(low);
        let normalized = normalized.contiguous()?;

        let mut mixed = Tensor::temporary(&[tokens, hidden], dtype);
        let total = tokens * hidden;
        if total > 0 {
            let module = compute::module(HYPER_CUDA, &[("KERNEL", Value::Text(mix_kernel))])?;
            compute::launch(
                &module,
                Grid::linear(total.div_ceil(256)),
                &mut [
                    Arg::Read(&normalized),
                    Arg::Read(&gate),
                    Arg::Write(&mut mixed),
                    Arg::from(tokens),
                    Arg::from(streams),
                    Arg::from(hidden),
                ],
            )?;
        }
        Ok((mixed, logits))
    }

    /// Normalizes and mixes `streams` (`[tokens, C · H]`) into the read-out representation
    /// `[tokens, H]` for a terminal mixer (`injects == false`).
    ///
    /// On Blackwell GPUs for the `C = 4, H = 2560, rank = 320` BF16 read-out shape (`tokens <= 128`),
    /// fuses all five steps (`hc_norm`, `down`, `low_act`, `up`, `mix_gate`) into one cooperative
    /// PDL kernel over raw weights without materializing `[tokens, C · H]` gate activations.
    pub fn norm_mix(&self, streams: &Tensor) -> Result<Tensor> {
        const FUSED_STREAMS: usize = 4;
        const FUSED_HIDDEN: usize = 2560;
        const FUSED_RANK: usize = 320;
        const FUSED_MAX_TOKENS: usize = 128;
        const FUSED_SPLITS: usize = 8;

        let tokens = streams.len();
        if tokens == 0 {
            return Ok(Tensor::temporary(
                &[0, self.streams.hidden],
                streams.dtype(),
            ));
        }

        if !self.injects
            && tokens <= FUSED_MAX_TOKENS
            && streams.dtype() == DType::Bf16
            && self.streams.streams == FUSED_STREAMS
            && self.streams.hidden == FUSED_HIDDEN
            && self.rank == FUSED_RANK
            && self.hc_norm.weight().dtype() == DType::Bf16
            && compute::properties()?.capability >= (10, 0)
            && let Some(down_w) = self.input_mix_weight_down.dense_weight()
            && let Some(up_w) = self.input_mix_weight_up.dense_weight()
            && down_w.dtype() == DType::Bf16
            && up_w.dtype() == DType::Bf16
        {
            let streams = streams.contiguous()?;
            let width = self.streams.width();
            let mut norm_buf = Tensor::temporary(&[tokens, width], DType::Bf16);
            let mut partial_buf =
                Tensor::temporary(&[tokens, FUSED_SPLITS, FUSED_RANK], DType::F32);
            let mut low_buf = Tensor::temporary(&[tokens, FUSED_RANK], DType::Bf16);
            let mut out = Tensor::temporary(&[tokens, FUSED_HIDDEN], DType::Bf16);
            let module = compute::module(HYPER_MIXER_CUDA, &[])?;
            compute::launch(
                &module,
                Grid::linear(1),
                &mut [
                    Arg::Read(&streams),
                    Arg::Read(self.hc_norm.weight()),
                    Arg::Read(down_w),
                    Arg::Read(up_w),
                    Arg::Write(&mut norm_buf),
                    Arg::Write(&mut partial_buf),
                    Arg::Write(&mut low_buf),
                    Arg::Write(&mut out),
                    Arg::from(self.hc_norm.eps()),
                    Arg::from(tokens),
                ],
            )?;
            return Ok(out);
        }

        let (mixed, _) = self.mix(&self.norm(streams)?)?;
        Ok(mixed)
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

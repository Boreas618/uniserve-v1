//! The audio VAE's encoder: a condition's soundtrack into its normalized latent rows (the
//! reference's `AutoencoderKLMiniMaxH3Audio` encoder and the mean of its posterior).
//!
//! ```text
//! features  = dac(samples)                       [2, latent_dim, frames], one stereo channel a row
//! rows      = pre_block(features[c]ᵀ)            [frames, latent_channels] for each channel c
//! mean      = mean_proj(rows of both channels)   a 1-tap convolution
//! latent    = (mean − latents_mean) / latents_std, the first channel's frames before the second's
//! ```
//!
//! The DAC encoder is strided widening stages of Snake-activated residual units over a
//! weight-normalized convolution's input (`block.0`, kernel 7):
//!
//! ```text
//! block.<s + 1>.block   per stage of stride r at the incoming width w:
//!     .0, .1, .2        residual units at dilations 1, 3, 9:
//!                           x += conv1x1(snake(conv7_dilated(snake(x))))
//!     .3                snake
//!     .4                conv, w → 2w channels, kernel 2r, stride r, padding ceil(r / 2)
//! block.<S + 1>         snake
//! block.<S + 2>         conv, → latent_dim channels, kernel 3, padding 1
//! ```
//!
//! The projection (`pre_block`) narrows each frame's features to the latent channels: a
//! layer-normalized shortcut projection, plus the causal attention of the frames' features in
//! `num_attention_heads` heads pooled to the latent channels and projected, then a gated GELU
//! feed-forward over the sum. Everything is FP32; a track is right-padded with zeros to whole
//! latent frames before it is encoded, as the reference pads it.

use layers::nn::Linear;
use layers::ops::{
    ActAndMul, ActAndMulArgs, AdaptiveAvgPool, AdaptiveAvgPoolArgs, DenseAttention,
    DenseAttentionArgs, LayerNorm, LayerNormArgs, Snake, SnakeArgs, activation,
};
use layers::prelude::*;
use layers::quantization::Quantization;

use crate::audio::{AudioVaeConfig, Convolution};
use layers::ops::made;

/// The residual units' dilations, in the order the checkpoint names the units.
const DILATIONS: [usize; 3] = [1, 3, 9];

/// The variance floor of every layer norm of the projection.
const LAYER_NORM_EPS: f32 = 1e-5;

/// A Snake activation's per-channel frequency, `[channels]`.
fn alpha(weights: &Weights<'_>) -> Result<Tensor> {
    let alpha = weights.at("alpha").tensor(&[], Parallel::None)?;
    let channels = alpha.shape().iter().product();
    alpha.reshape(&[channels])
}

/// `snake(x)` at the frequency `alpha`.
fn snake(x: &Tensor, alpha: &Tensor) -> Result<Tensor> {
    made(|out| call::<Snake>(SnakeArgs { x, alpha, out }))
}

/// One residual unit: Snake, dilated convolution, Snake, pointwise convolution, added back.
struct Unit {
    alphas: [Tensor; 2],
    convs: [Convolution; 2],
}

/// One strided stage: three residual units at the incoming width, a Snake and the widening
/// convolution.
struct Stage {
    units: Vec<Unit>,
    alpha: Tensor,
    widen: Convolution,
}

/// A layer norm with its gain and bias.
struct Norm {
    weight: Tensor,
    bias: Tensor,
}

impl Norm {
    fn new(weights: &Weights<'_>, width: usize) -> Result<Self> {
        Ok(Self {
            weight: weights.at("weight").tensor(&[width], Parallel::None)?,
            bias: weights.at("bias").tensor(&[width], Parallel::None)?,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        made(|out| {
            call::<LayerNorm>(LayerNormArgs {
                x,
                weight: &self.weight,
                bias: &self.bias,
                eps: LAYER_NORM_EPS,
                out,
            })
        })
    }
}

/// The projection of a frame's features to the latent channels (`pre_block`).
struct Projection {
    norm3: Norm,
    proj: Linear,
    norm1: Norm,
    /// The attention's query, key and value projections: windows of one fused `qkv` matrix,
    /// each with its own bias (`q_bias`, `zero_k_bias`, `v_bias`).
    query: Linear,
    key: Linear,
    value: Linear,
    attn_proj: Linear,
    norm2: Norm,
    mlp_norm: Norm,
    gate: Linear,
    up: Linear,
    down: Linear,
    heads: usize,
    head_dim: usize,
    latent_channels: usize,
}

impl Projection {
    fn new(config: &AudioVaeConfig, weights: &Weights<'_>) -> Result<Self> {
        let (wide, channels, heads) = (
            config.latent_dim as usize,
            config.latent_channels as usize,
            config.num_attention_heads as usize,
        );
        if channels == 0 || heads == 0 || wide <= channels || !wide.is_multiple_of(channels) {
            return Err(Error::new(format!(
                "the audio encoder projects {wide} features to {channels} latent channels over \
                 {heads} heads: the channels divide the features, which are wider than them"
            )));
        }
        if !wide.is_multiple_of(heads) {
            return Err(Error::new(format!(
                "{wide} audio features do not divide among {heads} heads"
            )));
        }

        // The fused matrix's windows, `[wide, wide]` each, in query, key, value order.
        let attn = weights.at("attn");
        let window = |index: usize, bias: &str| -> Result<Linear> {
            let rows = index * wide..(index + 1) * wide;
            let weight = attn
                .at("qkv")
                .at("weight")
                .select(&[wide, wide], &[(0, std::slice::from_ref(&rows))])?;
            let bias = attn.at(bias).tensor(&[wide], Parallel::None)?;
            Ok(Linear::from_weight(weight).with_bias(bias))
        };
        let mlp = weights.at("mlp");
        let stored_biased = |w: Weights<'_>| -> Result<Linear> {
            let weight = w.at("weight").tensor(&[], Parallel::None)?;
            let bias = w.at("bias").tensor(&[], Parallel::None)?;
            Ok(Linear::from_weight(weight).with_bias(bias))
        };

        Ok(Self {
            norm3: Norm::new(&weights.at("norm3"), wide)?,
            proj: Linear::biased(
                weights.at("proj"),
                &Quantization::DENSE,
                wide,
                channels,
                Parallel::None,
            )?,
            norm1: Norm::new(&weights.at("norm1"), wide)?,
            query: window(0, "q_bias")?,
            key: window(1, "zero_k_bias")?,
            value: window(2, "v_bias")?,
            attn_proj: Linear::biased(
                attn.at("proj"),
                &Quantization::DENSE,
                channels,
                channels,
                Parallel::None,
            )?,
            norm2: Norm::new(&weights.at("norm2"), channels)?,
            mlp_norm: Norm::new(&mlp.at("norm"), channels)?,
            gate: stored_biased(mlp.at("w0"))?,
            up: stored_biased(mlp.at("w1"))?,
            down: stored_biased(mlp.at("w2"))?,
            heads,
            head_dim: wide / heads,
            latent_channels: channels,
        })
    }

    /// One channel's features `x`, `[frames, latent_dim]` FP32, projected: `[frames,
    /// latent_channels]`.
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let frames = x.len();
        let headed = |rows: Tensor| rows.reshape(&[frames, self.heads, self.head_dim]);

        let shortcut = self.proj.forward(&self.norm3.forward(x)?)?;

        // Causal attention over the frames at the default scale, its heads and each head's
        // width pooled to the latent channels as one pool whose rows are the heads.
        let normalized = self.norm1.forward(x)?;
        let (query, key, value) = (
            headed(self.query.forward(&normalized)?)?,
            headed(self.key.forward(&normalized)?)?,
            headed(self.value.forward(&normalized)?)?,
        );
        drop(normalized);
        let attended = made(|out| {
            call::<DenseAttention>(DenseAttentionArgs {
                query: &query,
                key: &key,
                value: &value,
                scale: (self.head_dim as f32).sqrt().recip(),
                causal: 1,
                out,
            })
        })?;
        drop((query, key, value));
        let pooled = made(|out| {
            call::<AdaptiveAvgPool>(AdaptiveAvgPoolArgs {
                x: &attended,
                columns: self.latent_channels,
                out,
            })
        })?
        .reshape(&[frames, self.latent_channels])?;
        let hidden = shortcut.broadcast_add(&self.attn_proj.forward(&pooled)?)?;

        // The gated feed-forward over the twice-normalized sum, added back.
        let normalized = self.mlp_norm.forward(&self.norm2.forward(&hidden)?)?;
        let gated = made(|out| {
            call::<ActAndMul>(ActAndMulArgs {
                gate: &self.gate.forward(&normalized)?,
                value: &self.up.forward(&normalized)?,
                activation: activation::GELU_TANH,
                stepwise: 0,
                out,
            })
        })?;
        self.down.forward(&gated)?.broadcast_add(&hidden)
    }
}

/// The audio VAE's encoder.
pub(crate) struct AudioEncoder {
    input: Convolution,
    stages: Vec<Stage>,
    /// The Snake before the output convolution.
    alpha: Tensor,
    output: Convolution,
    projection: Projection,
    /// A one-by-one convolution over the projected rows: the posterior's mean.
    mean_proj: Convolution,
    /// `[latent_channels]` FP32: the latent space's per-channel mean and deviation.
    latents_mean: Tensor,
    latents_std: Tensor,
    /// The samples one latent frame covers: the product of the stages' strides.
    hop: usize,
    latent_channels: usize,
    channels: usize,
}

impl AudioEncoder {
    /// The encoder at `weights` (the audio VAE's directory): `encoder.block`, `pre_block` and
    /// `mean_proj`.
    pub(crate) fn new(config: &AudioVaeConfig, weights: &Weights<'_>) -> Result<Self> {
        if config.encoder_rates.is_empty() || config.encoder_rates.contains(&0) {
            return Err(Error::new(format!(
                "an audio encoder of the strides {:?}",
                config.encoder_rates
            )));
        }
        let block = weights.at("encoder").at("block");
        let input = Convolution::biased(&block.at(0), (1, 3, 1))?;

        let stages = config
            .encoder_rates
            .iter()
            .enumerate()
            .map(|(index, &stride)| {
                let stride = stride as usize;
                let stage = block.at(index + 1).at("block");
                let units = DILATIONS
                    .iter()
                    .enumerate()
                    .map(|(unit, &dilation)| {
                        let module = stage.at(unit).at("block");
                        Ok(Unit {
                            alphas: [alpha(&module.at(0))?, alpha(&module.at(2))?],
                            convs: [
                                Convolution::biased(&module.at(1), (1, 3 * dilation, dilation))?,
                                Convolution::biased(&module.at(3), (1, 0, 1))?,
                            ],
                        })
                    })
                    .collect::<Result<Vec<_>>>()?;

                Ok(Stage {
                    units,
                    alpha: alpha(&stage.at(3))?,
                    widen: Convolution::biased(&stage.at(4), (stride, stride.div_ceil(2), 1))?,
                })
            })
            .collect::<Result<Vec<_>>>()?;

        let last = config.encoder_rates.len();
        let mean_proj = Convolution::biased(&weights.at("mean_proj"), (1, 0, 1))?;
        let channels = config.latent_channels as usize;
        if config.latents_mean.len() != channels || config.latents_std.len() != channels {
            return Err(Error::new(format!(
                "the audio latent statistics hold {} means and {} deviations for {channels} \
                 channels",
                config.latents_mean.len(),
                config.latents_std.len()
            )));
        }
        let statistic =
            |values: &[f32]| -> Result<Tensor> { mean_proj.device_tensor(values, &[channels]) };

        Ok(Self {
            input,
            stages,
            alpha: alpha(&block.at(last + 1))?,
            output: Convolution::biased(&block.at(last + 2), (1, 1, 1))?,
            projection: Projection::new(config, &weights.at("pre_block"))?,
            latents_mean: statistic(&config.latents_mean)?,
            latents_std: statistic(&config.latents_std)?,
            mean_proj,
            hop: config
                .encoder_rates
                .iter()
                .map(|rate| *rate as usize)
                .product(),
            latent_channels: channels,
            channels: config.channels(),
        })
    }

    /// The samples of one latent frame: a track encodes in whole hops.
    pub(crate) fn hop(&self) -> usize {
        self.hop
    }

    /// A track's normalized latent rows: `samples`, `[2, 1, padded]` FP32, one row per stereo
    /// channel right-padded with zeros to whole hops, to `[2 · frames, latent_channels]` FP32,
    /// the first channel's frames before the second's: the rows the denoiser's audio input
    /// projection reads. The stereo pair is the batch: each channel is encoded and attended
    /// alone.
    pub(crate) fn encode(&self, samples: &Tensor) -> Result<Tensor> {
        let stereo = self.channels;
        let frames = match samples.shape().as_slice() {
            &[batch, 1, length] if batch == stereo && length > 0 && length % self.hop == 0 => {
                length / self.hop
            }
            dims => {
                return Err(Error::new(format!(
                    "the audio encoder reads the stereo pair as [{stereo}, 1, samples] of whole \
                     {}-sample latent frames, not {dims:?}",
                    self.hop
                )));
            }
        };

        // `[2, latent_dim, frames]` features.
        let mut hidden = self.input.forward(samples)?;
        for stage in &self.stages {
            for unit in &stage.units {
                let first = unit.convs[0].forward(&snake(&hidden, &unit.alphas[0])?)?;
                let second = unit.convs[1].forward(&snake(&first, &unit.alphas[1])?)?;
                drop(first);
                hidden = hidden.broadcast_add(&second)?;
            }
            hidden = stage.widen.forward(&snake(&hidden, &stage.alpha)?)?;
        }
        let features = self.output.forward(&snake(&hidden, &self.alpha)?)?;
        drop(hidden);

        // Each channel's frames as rows, projected; the projection never mixes the two.
        let wide = features.shape()[1];
        let projected = (0..stereo)
            .map(|channel| {
                let rows = features
                    .narrow(0, channel, 1)?
                    .reshape(&[wide, frames])?
                    .transpose(0, 1)?
                    .contiguous()?;
                self.projection.forward(&rows)
            })
            .collect::<Result<Vec<Tensor>>>()?;
        drop(features);

        // The posterior's mean over `[2, latent_channels, frames]`, then the latent space's
        // normalization over `[2, frames, latent_channels]`, a subtraction and a division.
        let stacked = concat(&[&projected[0], &projected[1]], 0)?
            .reshape(&[stereo, frames, self.latent_channels])?
            .permute(&[0, 2, 1])?;
        let mean = self.mean_proj.forward(&stacked)?;
        mean.permute(&[0, 2, 1])?
            .broadcast_sub(&self.latents_mean)?
            .broadcast_div(&self.latents_std)?
            .reshape(&[stereo * frames, self.latent_channels])
    }
}

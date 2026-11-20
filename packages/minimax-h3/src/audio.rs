//! The audio VAE's decoder: a track's latents restored and turned into a stereo 32-kHz waveform
//! by a BigVGAN vocoder (the reference's `AutoencoderKLMiniMaxH3Audio`).
//!
//! ```text
//! restored  = latents · std + mean                   [2, 32, frames], FP32
//! x         = dec_in_proj(restored)                  a 1-tap convolution to 2048 channels
//! x         = conv_pre(x)                            7 taps to 1024 channels
//! stage i   = mean of the AMP blocks of ups_i(x)     each halves the channels and upsamples
//! waveform  = conv_post(activation_post(x))          one channel
//! ```
//!
//! Every convolution's weight is weight-normalized in the checkpoint; the base reads the
//! normalized weight. Everything is FP32.

use layers::ops::{
    Activation1d, Activation1dArgs, Conv1d, Conv1dArgs, ConvTranspose1d, ConvTranspose1dArgs,
};
use layers::prelude::*;
use serde_json::Value;

use crate::config::AUDIO_CHANNELS;

/// The anti-aliased activations' upsampling ratio.
const ACTIVATION_RATIO: usize = 2;

/// A tensor the operator `launch` binds.
fn made(launch: impl FnOnce(&mut Tensor) -> Result<()>) -> Result<Tensor> {
    let mut out = Tensor::unbound();
    launch(&mut out)?;
    Ok(out)
}

/// The audio VAE's configuration, `audio_vae/config.json`: what its encoder and its decoder
/// read of it.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct AudioVaeConfig {
    /// The DAC encoder's first width, doubled by each of its stages of stride `encoder_rates`.
    pub(crate) encoder_dim: u32,
    pub(crate) encoder_rates: Vec<u32>,
    /// The features the encoder writes per latent frame, and the heads its projection attends
    /// them in.
    pub(crate) latent_dim: u32,
    pub(crate) num_attention_heads: u32,
    pub(crate) latent_channels: u32,
    rates: Vec<u32>,
    kernels: Vec<u32>,
    resblock_kernels: Vec<u32>,
    resblock_dilations: Vec<Vec<u32>>,
    pub(crate) latents_mean: Vec<f32>,
    pub(crate) latents_std: Vec<f32>,
}

impl AudioVaeConfig {
    pub(crate) fn read(checkpoint: &Checkpoint) -> Result<Self> {
        let file = "audio_vae/config.json";
        let value: Value = serde_json::from_slice(&checkpoint.file(file)?)?;
        let counts = |value: &Value| -> Vec<u32> {
            value
                .as_array()
                .map(|counts| {
                    counts
                        .iter()
                        .filter_map(Value::as_u64)
                        .map(|c| c as u32)
                        .collect()
                })
                .unwrap_or_default()
        };
        let field = |name: &str| -> Result<&Value> {
            value
                .get(name)
                .ok_or_else(|| Error::new(format!("{file} states no `{name}`")))
        };
        let statistics = |name: &str| -> Result<Vec<f32>> {
            Ok(field(name)?
                .as_array()
                .map(|values| {
                    values
                        .iter()
                        .filter_map(Value::as_f64)
                        .map(|v| v as f32)
                        .collect()
                })
                .unwrap_or_default())
        };

        Ok(Self {
            encoder_dim: field("encoder_dim")?.as_u64().unwrap_or(0) as u32,
            encoder_rates: counts(field("encoder_rates")?),
            latent_dim: field("latent_dim")?.as_u64().unwrap_or(0) as u32,
            num_attention_heads: field("num_attention_heads")?.as_u64().unwrap_or(0) as u32,
            latent_channels: field("latent_channels")?.as_u64().unwrap_or(0) as u32,
            rates: counts(field("decoder_rates")?),
            kernels: counts(field("decoder_kernel_sizes")?),
            resblock_kernels: counts(field("resblock_kernel_sizes")?),
            resblock_dilations: field("resblock_dilation_sizes")?
                .as_array()
                .map(|blocks| blocks.iter().map(counts).collect())
                .unwrap_or_default(),
            latents_mean: statistics("latents_mean")?,
            latents_std: statistics("latents_std")?,
        })
    }
}

/// A one-dimensional convolution and its config.
pub(crate) struct Convolution {
    weight: Tensor,
    bias: Option<Tensor>,
    stride: usize,
    padding: usize,
    dilation: usize,
    /// Whether it is the transposed convolution of an upsampling.
    transposed: bool,
}

impl Convolution {
    /// The convolution at `weights` without a bias, at `(stride, padding, dilation)`.
    pub(crate) fn new(
        weights: &Weights<'_>,
        (stride, padding, dilation): (usize, usize, usize),
    ) -> Result<Self> {
        Ok(Self {
            weight: weights.at("weight").tensor(&[], Parallel::None)?,
            bias: None,
            stride,
            padding,
            dilation,
            transposed: false,
        })
    }

    /// The convolution at `weights` with its bias.
    pub(crate) fn biased(weights: &Weights<'_>, config: (usize, usize, usize)) -> Result<Self> {
        Ok(Self {
            bias: Some(weights.at("bias").tensor(&[], Parallel::None)?),
            ..Self::new(weights, config)?
        })
    }

    /// A transposed biased convolution at `weights`, for upsampling stages.
    pub(crate) fn transposed(weights: &Weights<'_>, config: (usize, usize, usize)) -> Result<Self> {
        Ok(Self {
            transposed: true,
            ..Self::biased(weights, config)?
        })
    }

    /// Uploads host `values` with `shape` onto the same device as this convolution's weights.
    pub(crate) fn device_tensor(&self, values: &[f32], shape: &[usize]) -> Result<Tensor> {
        Tensor::host(values, shape)?.to_device(&self.weight)
    }

    /// The convolution of `x`, `[batch, channels, length]`.
    pub(crate) fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let unbound = Tensor::unbound();
        let bias = self.bias.as_ref().unwrap_or(&unbound);

        made(|out| match self.transposed {
            false => call::<Conv1d>(Conv1dArgs {
                x,
                weight: &self.weight,
                bias,
                stride: self.stride,
                padding: self.padding,
                dilation: self.dilation,
                groups: 1,
                out,
            }),
            true => call::<ConvTranspose1d>(ConvTranspose1dArgs {
                x,
                weight: &self.weight,
                bias,
                stride: self.stride,
                padding: self.padding,
                dilation: self.dilation,
                groups: 1,
                out,
            }),
        })
    }
}

/// BigVGAN's anti-aliased snake activation.
struct Activation {
    alpha: Tensor,
    beta: Tensor,
    filter_up: Tensor,
    filter_down: Tensor,
}

impl Activation {
    fn new(weights: &Weights<'_>) -> Result<Self> {
        let tensor = |name: &str| weights.at(name).tensor(&[], Parallel::None);
        Ok(Self {
            alpha: tensor("act.alpha")?,
            beta: tensor("act.beta")?,
            filter_up: tensor("upsample.filter")?,
            filter_down: tensor("downsample.lowpass.filter")?,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        made(|out| {
            call::<Activation1d>(Activation1dArgs {
                x,
                alpha: &self.alpha,
                beta: &self.beta,
                filter_up: &self.filter_up,
                filter_down: &self.filter_down,
                ratio: ACTIVATION_RATIO,
                out,
            })
        })
    }
}

/// One step of an AMP block: activation, dilated convolution, activation, convolution, and the
/// residual.
struct AmpStep {
    first_activation: Activation,
    first: Convolution,
    second_activation: Activation,
    second: Convolution,
}

/// One stage of the vocoder: the upsampling and its AMP blocks, whose outputs are averaged.
struct Stage {
    upsample: Convolution,
    blocks: Vec<Vec<AmpStep>>,
}

/// The audio VAE's decoder.
pub(crate) struct AudioDecoder {
    latents_mean: Tensor,
    latents_std: Tensor,
    dec_in_proj: Convolution,
    conv_pre: Convolution,
    stages: Vec<Stage>,
    /// `1 / blocks`, FP32: a stage's average is the sum's product with it.
    average: Tensor,
    activation_post: Activation,
    conv_post: Convolution,
    latent_channels: usize,
    rates: Vec<u32>,
}

impl AudioDecoder {
    /// The decoder at `weights` (the audio VAE's directory).
    pub(crate) fn new(config: AudioVaeConfig, weights: &Weights<'_>) -> Result<Self> {
        let decoder = weights.at("decoder");
        let kernels = config.resblock_kernels.len();

        let stages = config
            .rates
            .iter()
            .zip(&config.kernels)
            .enumerate()
            .map(|(index, (&rate, &kernel))| {
                let upsample = Convolution::transposed(
                    &decoder.at("ups").at(index).at(0),
                    (rate as usize, ((kernel - rate) / 2) as usize, 1),
                )?;

                let blocks = config
                    .resblock_kernels
                    .iter()
                    .zip(&config.resblock_dilations)
                    .enumerate()
                    .map(|(block, (&kernel, dilations))| {
                        let weights = decoder.at("resblocks").at(index * kernels + block);
                        let kernel = kernel as usize;
                        dilations
                            .iter()
                            .enumerate()
                            .map(|(step, &dilation)| {
                                let dilation = dilation as usize;
                                let activations = weights.at("activations");
                                Ok(AmpStep {
                                    first_activation: Activation::new(&activations.at(2 * step))?,
                                    first: Convolution::biased(
                                        &weights.at("convs1").at(step),
                                        (1, dilation * (kernel - 1) / 2, dilation),
                                    )?,
                                    second_activation: Activation::new(
                                        &activations.at(2 * step + 1),
                                    )?,
                                    second: Convolution::biased(
                                        &weights.at("convs2").at(step),
                                        (1, (kernel - 1) / 2, 1),
                                    )?,
                                })
                            })
                            .collect::<Result<Vec<_>>>()
                    })
                    .collect::<Result<Vec<_>>>()?;

                Ok(Stage { upsample, blocks })
            })
            .collect::<Result<Vec<_>>>()?;

        let dec_in_proj = Convolution::biased(&weights.at("dec_in_proj"), (1, 0, 1))?;
        let channels = config.latent_channels as usize;
        let statistic = |values: &[f32]| -> Result<Tensor> {
            dec_in_proj.device_tensor(values, &[values.len(), 1])
        };

        Ok(Self {
            latents_mean: statistic(&config.latents_mean)?,
            latents_std: statistic(&config.latents_std)?,
            average: dec_in_proj.device_tensor(&[1.0 / kernels as f32], &[1])?,
            conv_pre: Convolution::biased(&decoder.at("conv_pre"), (1, 3, 1))?,
            stages,
            activation_post: Activation::new(&decoder.at("activation_post"))?,
            conv_post: Convolution::new(&decoder.at("conv_post"), (1, 3, 1))?,
            dec_in_proj,
            latent_channels: channels,
            rates: config.rates,
        })
    }

    /// The samples a track of `frames` latent frames decodes to.
    fn samples(&self, frames: usize) -> usize {
        self.rates
            .iter()
            .fold(frames, |samples, rate| samples * *rate as usize)
    }

    /// Decodes a track of `frames` latent frames from `latents` (its denoiser rows, channel-major:
    /// the first stereo channel's frames before the second's) into `audio`, `[2, samples]` FP32.
    pub(crate) fn decode(&self, frames: usize, latents: &Tensor, audio: &mut Tensor) -> Result<()> {
        let stereo = AUDIO_CHANNELS as usize;
        let samples = self.samples(frames);

        let track = latents
            .reshape(&[stereo, frames, self.latent_channels])?
            .permute(&[0, 2, 1])?;
        let restored = track
            .broadcast_mul(&self.latents_std)?
            .broadcast_add(&self.latents_mean)?;
        drop(track);

        let mut current = self
            .conv_pre
            .forward(&self.dec_in_proj.forward(&restored)?)?;
        drop(restored);
        for stage in &self.stages {
            let upsampled = stage.upsample.forward(&current)?;

            // The blocks' outputs summed in block order, then the average.
            let mut sum: Option<Tensor> = None;
            for steps in &stage.blocks {
                let mut running: Option<Tensor> = None;
                for step in steps {
                    let input = running.as_ref().unwrap_or(&upsampled);
                    let convolved = step.first.forward(&step.first_activation.forward(input)?)?;
                    let residual = step
                        .second
                        .forward(&step.second_activation.forward(&convolved)?)?;
                    running = Some(input.broadcast_add(&residual)?);
                }
                let running = running.ok_or_else(|| Error::new("an AMP block of no step"))?;
                sum = Some(match sum {
                    Some(sum) => sum.broadcast_add(&running)?,
                    None => running,
                });
            }
            let sum = sum.ok_or_else(|| Error::new("a vocoder stage of no block"))?;
            current = sum.broadcast_mul(&self.average)?;
        }

        let waveform = self
            .conv_post
            .forward(&self.activation_post.forward(&current)?)?;
        audio.slice_set(&waveform.reshape(&[stereo, samples])?, 0, 0)
    }
}

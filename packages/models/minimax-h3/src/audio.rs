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

use hlse::primitives::ProductPrecision;
use hlse::primitives::{PcmInterleave, PcmInterleaveArgs};
use layers::ops::{Activation1d, Activation1dArgs, Window, conv, made};
use layers::prelude::*;
use serde::Deserialize;

use crate::config::sidecar;
use crate::request::{AUDIO_CHANNELS, AUDIO_SAMPLE_RATE};

/// The anti-aliased activations' upsampling ratio.
const ACTIVATION_RATIO: usize = 2;

/// The audio VAE's configuration, `audio_vae/config.json`: what its encoder and its decoder
/// read of it.
#[derive(Clone, Debug, PartialEq, Deserialize)]
pub(crate) struct AudioVaeConfig {
    /// The DAC encoder's first width, doubled by each of its stages of stride `encoder_rates`.
    pub(crate) encoder_dim: u32,
    pub(crate) encoder_rates: Vec<u32>,
    /// The features the encoder writes per latent frame, and the heads its projection attends
    /// them in.
    pub(crate) latent_dim: u32,
    pub(crate) num_attention_heads: u32,
    pub(crate) latent_channels: u32,
    pub(crate) decoder_dim: u32,
    #[serde(rename = "decoder_rates")]
    rates: Vec<u32>,
    #[serde(rename = "decoder_kernel_sizes")]
    kernels: Vec<u32>,
    #[serde(rename = "resblock_kernel_sizes")]
    resblock_kernels: Vec<u32>,
    #[serde(rename = "resblock_dilation_sizes")]
    resblock_dilations: Vec<Vec<u32>>,
    pub(crate) latents_mean: Vec<f32>,
    pub(crate) latents_std: Vec<f32>,
    /// Output waveform channel count stated in `audio_vae/config.json` (defaults to stereo
    /// [`AUDIO_CHANNELS`] when omitted).
    #[serde(default)]
    pub(crate) output_channel: Option<u32>,
    /// Waveform sample rate in Hz stated in `audio_vae/config.json` (accepting either
    /// `sample_rate` or `sampling_rate`; defaults to [`AUDIO_SAMPLE_RATE`] when omitted).
    #[serde(default, alias = "sampling_rate")]
    pub(crate) sample_rate: Option<u32>,
}

impl AudioVaeConfig {
    pub(crate) fn read(checkpoint: &Checkpoint) -> Result<Self> {
        let config: Self = sidecar(checkpoint, "audio_vae/config.json")?;
        config.validate_media_contract()?;
        Ok(config)
    }

    /// Validated waveform channel count from `audio_vae/config.json`.
    pub(crate) fn channels(&self) -> usize {
        self.output_channel.unwrap_or(AUDIO_CHANNELS) as usize
    }

    /// Validates all architectural bounds, latent statistics, and MiniMax-H3's stereo 32 kHz
    /// media container contract on `audio_vae/config.json`.
    pub(crate) fn validate_media_contract(&self) -> Result<()> {
        for (name, value) in [
            ("encoder_dim", self.encoder_dim),
            ("latent_dim", self.latent_dim),
            ("num_attention_heads", self.num_attention_heads),
            ("latent_channels", self.latent_channels),
            ("decoder_dim", self.decoder_dim),
        ] {
            if value == 0 {
                return Err(Error::new(format!(
                    "audio_vae/config.json: {name} must be positive"
                )));
            }
        }
        if !self.latent_dim.is_multiple_of(self.num_attention_heads) {
            return Err(Error::new(format!(
                "audio_vae/config.json: latent_dim ({}) must be a multiple of num_attention_heads ({})",
                self.latent_dim, self.num_attention_heads
            )));
        }
        if self.encoder_rates.is_empty() || self.encoder_rates.contains(&0) {
            return Err(Error::new(
                "audio_vae/config.json: encoder_rates must be non-empty and positive",
            ));
        }
        if self.rates.is_empty()
            || self.rates.len() != self.kernels.len()
            || self.rates.contains(&0)
            || self.kernels.contains(&0)
        {
            return Err(Error::new(
                "audio_vae/config.json: decoder_rates and decoder_kernel_sizes must be non-empty, equal-length, and positive",
            ));
        }
        if self.resblock_kernels.is_empty()
            || self.resblock_kernels.len() != self.resblock_dilations.len()
            || self.resblock_kernels.contains(&0)
            || self
                .resblock_dilations
                .iter()
                .any(|d| d.is_empty() || d.contains(&0))
        {
            return Err(Error::new(
                "audio_vae/config.json: resblock_kernel_sizes and resblock_dilation_sizes must be non-empty, equal-length, and positive",
            ));
        }
        let channels = self.latent_channels as usize;
        if self.latents_mean.len() != channels || self.latents_std.len() != channels {
            return Err(Error::new(format!(
                "audio_vae/config.json: latents_mean ({}) / latents_std ({}) must match latent_channels ({channels})",
                self.latents_mean.len(),
                self.latents_std.len()
            )));
        }
        if self.latents_mean.iter().any(|v| !v.is_finite()) {
            return Err(Error::new(
                "audio_vae/config.json: latents_mean contains non-finite value",
            ));
        }
        if self.latents_std.iter().any(|v| !v.is_finite() || *v <= 0.0) {
            return Err(Error::new(
                "audio_vae/config.json: latents_std values must be finite and positive",
            ));
        }
        if let Some(ch) = self.output_channel
            && ch != AUDIO_CHANNELS
        {
            return Err(Error::new(format!(
                "audio_vae/config.json states output_channel={ch}, expected stereo {AUDIO_CHANNELS}"
            )));
        }
        if let Some(sr) = self.sample_rate
            && sr != AUDIO_SAMPLE_RATE
        {
            return Err(Error::new(format!(
                "audio_vae/config.json states sample_rate={sr}, expected {AUDIO_SAMPLE_RATE} Hz"
            )));
        }
        Ok(())
    }

    /// The samples a track of `frames` latent frames decodes to: each decoder stage upsamples
    /// by its rate.
    pub(crate) fn samples(&self, frames: usize) -> usize {
        self.rates
            .iter()
            .fold(frames, |samples, rate| samples * *rate as usize)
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

    /// The convolution of `x`, `[batch, channels, length]`, its products exact FP32.
    pub(crate) fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let window = Window::linear(
            self.stride as u32,
            self.padding as u32,
            self.dilation as u32,
        );

        conv(
            x,
            &self.weight,
            self.bias.as_ref(),
            window,
            self.transposed,
            ProductPrecision::Exact,
        )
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
    /// The configuration the decoder was built from, whose upsampling rates fix the samples a
    /// track decodes to ([`AudioVaeConfig::samples`]).
    config: AudioVaeConfig,
}

impl AudioDecoder {
    /// The decoder at `weights` (the audio VAE's directory).
    pub(crate) fn new(config: &AudioVaeConfig, weights: &Weights<'_>) -> Result<Self> {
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
            config: config.clone(),
        })
    }

    /// Interleaves `waveform`, `[2, samples]` FP32, into `out`, `[samples, 2]` 16-bit PCM, each
    /// sample clamped and rounded as [`PcmInterleave`] states: the soundtrack the base muxes.
    pub(crate) fn pcm(waveform: &Tensor, out: &mut Tensor) -> Result<()> {
        let samples = waveform.shape()[1];
        let (left, right) = (waveform.narrow(0, 0, 1)?, waveform.narrow(0, 1, 1)?);

        call::<PcmInterleave>(PcmInterleaveArgs {
            left: &left.reshape(&[samples])?,
            right: &right.reshape(&[samples])?,
            out,
            samples,
        })
    }

    /// The samples a track of `frames` latent frames decodes to.
    pub(crate) fn samples(&self, frames: usize) -> usize {
        self.config.samples(frames)
    }

    /// Decodes a track of `frames` latent frames from `latents` (its denoiser rows, channel-major:
    /// the first stereo channel's frames before the second's) into `audio`, `[2, samples]` FP32.
    pub(crate) fn decode(&self, frames: usize, latents: &Tensor, audio: &mut Tensor) -> Result<()> {
        let stereo = self.config.channels();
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

#[cfg(test)]
mod tests {
    use super::*;

    fn valid_audio_vae_json() -> serde_json::Value {
        serde_json::json!({
            "encoder_dim": 64,
            "encoder_rates": [2, 4, 4, 5, 5],
            "latent_dim": 2048,
            "num_attention_heads": 8,
            "latent_channels": 32,
            "decoder_dim": 1024,
            "decoder_rates": [5, 5, 2, 2, 2, 2, 2],
            "decoder_kernel_sizes": [9, 9, 4, 4, 4, 4, 4],
            "resblock_kernel_sizes": [3, 7, 11],
            "resblock_dilation_sizes": [[1, 3, 5], [1, 3, 5], [1, 3, 5]],
            "sampling_rate": 32000,
            "latents_mean": vec![0.0_f32; 32],
            "latents_std": vec![1.0_f32; 32]
        })
    }

    #[test]
    fn audio_vae_config_accepts_sampling_rate_alias_and_rejects_bad_bounds() {
        let cfg: AudioVaeConfig =
            serde_json::from_value(valid_audio_vae_json()).expect("valid audio vae json");
        assert_eq!(cfg.sample_rate, Some(32_000));
        assert_eq!(cfg.channels(), 2);
        assert_eq!(cfg.samples(1), 800);
        assert!(cfg.validate_media_contract().is_ok());

        for (field, bad) in [
            ("sampling_rate", serde_json::json!(44100)),
            ("output_channel", serde_json::json!(1)),
            ("encoder_dim", serde_json::json!(0)),
            ("decoder_dim", serde_json::json!(0)),
            ("num_attention_heads", serde_json::json!(7)),
            ("decoder_rates", serde_json::json!([5, 0])),
            ("resblock_dilation_sizes", serde_json::json!([[1, 3, 5]])),
            ("latents_std", serde_json::json!(vec![0.0_f32; 32])),
        ] {
            let mut mutated = valid_audio_vae_json();
            mutated[field] = bad;
            let parsed: AudioVaeConfig = serde_json::from_value(mutated).expect("json");
            assert!(
                parsed.validate_media_contract().is_err(),
                "expected AudioVaeConfig to reject {field}"
            );
        }
    }
}

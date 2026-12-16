//! The video VAE's encoder: a condition's pixels into its normalized latent (the reference's
//! `EncoderFCN3D` and posterior sample, `vae_cnn.py`).
//!
//! Causal three-dimensional convolutions over per-frame group normalizations, every convolution
//! FP32 with TF32 products allowed. A stride-`s` temporal convolution pads two frames in front
//! and none behind; a spatial downsampling pads the bottom and the right by one pixel. A
//! condition is cut into the clips of the frame rule, each clip encoded alone in overlapping
//! tiles whose moments, projected by `quant_conv`, cross-fade where they meet. The posterior is
//! sampled from the condition's moments under a fixed seed, rounded through FP16 as the
//! reference does, and normalized by the latent space's statistics.

use hlse::primitives::{ProductPrecision, Unary};
use layers::ops::{
    CausalPad, CausalPadArgs, FrameNormPad, FrameNormPadArgs, PhiloxNormalLike,
    PhiloxNormalLikeArgs, StitchTiles, StitchTilesArgs, Window, conv, made, padding,
};
use layers::prelude::*;
use serde::Deserialize;

use crate::config::sidecar;
use crate::request::FRAMES;
use crate::vae::tile_ranges;

/// The frames a causal convolution pads in front of the first.
const CAUSAL_FRONT: usize = 2;

/// The seed every condition's posterior is sampled under: the reference runtime's.
const POSTERIOR_SEED: u64 = 42;

/// How a causal convolution pads the rows and columns at a raster's edges
/// (`spatial_padding_mode`), as PyTorch's `F.pad` modes name them.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
enum PaddingMode {
    Reflect,
    Replicate,
}

/// What the encoder reads of `vae/config.json`.
#[derive(Clone, Debug, PartialEq, Deserialize)]
pub(crate) struct EncoderConfig {
    in_channels: usize,
    block_out_channels: Vec<usize>,
    layers_per_block: usize,
    #[serde(rename = "spatial_downsample_factors")]
    spatial_factors: Vec<usize>,
    #[serde(rename = "temporal_downsample_factors")]
    temporal_factors: Vec<usize>,
    #[serde(rename = "norm_num_groups")]
    groups: usize,
    #[serde(rename = "norm_eps")]
    eps: f32,
    #[serde(rename = "spatial_padding_mode")]
    padding_mode: PaddingMode,
    latent_channels: usize,
    latents_mean: Vec<f32>,
    latents_std: Vec<f32>,
}

/// One downsampling stage of the encoder: its width transition and downsampling strides.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct DownStage {
    in_channels: usize,
    out_channels: usize,
    spatial_factor: usize,
    temporal_factor: usize,
}

impl EncoderConfig {
    pub(crate) fn read(checkpoint: &Checkpoint) -> Result<Self> {
        let config: Self = sidecar(checkpoint, "vae/config.json")?;
        config.validate()?;
        Ok(config)
    }

    #[cfg(test)]
    pub(crate) fn parse_json(raw: &str) -> Result<Self> {
        let config: Self =
            serde_json::from_str(raw).map_err(|e| Error::new(format!("vae/config.json: {e}")))?;
        config.validate()?;
        Ok(config)
    }

    /// Validates all scalar bounds, stage divisibility, and latent statistic vectors.
    fn validate(&self) -> Result<()> {
        if self.in_channels == 0 {
            return Err(Error::new("vae/config.json: in_channels must be positive"));
        }
        if self.groups == 0 {
            return Err(Error::new(
                "vae/config.json: norm_num_groups must be positive",
            ));
        }
        if !self.eps.is_finite() || self.eps <= 0.0 {
            return Err(Error::new(format!(
                "vae/config.json: norm_eps ({}) must be finite and positive",
                self.eps
            )));
        }
        if self.latent_channels == 0 {
            return Err(Error::new(
                "vae/config.json: latent_channels must be positive",
            ));
        }
        if self.layers_per_block == 0 {
            return Err(Error::new(
                "vae/config.json: layers_per_block must be positive",
            ));
        }
        let _ = self.stages()?;
        if self.latents_mean.len() != self.latent_channels
            || self.latents_std.len() != self.latent_channels
        {
            return Err(Error::new(format!(
                "vae/config.json: latents_mean ({}) / latents_std ({}) must match latent_channels ({})",
                self.latents_mean.len(),
                self.latents_std.len(),
                self.latent_channels
            )));
        }
        if self.latents_mean.iter().any(|v| !v.is_finite()) {
            return Err(Error::new(
                "vae/config.json: latents_mean contains non-finite value",
            ));
        }
        if self.latents_std.iter().any(|v| !v.is_finite() || *v <= 0.0) {
            return Err(Error::new(
                "vae/config.json: latents_std values must be finite and positive",
            ));
        }
        Ok(())
    }

    /// The encoder's downsampling stages, validating that the parallel stage arrays are non-empty,
    /// agree in length, and carry positive channels/factors divisible by `norm_num_groups`.
    fn stages(&self) -> Result<Vec<DownStage>> {
        let count = self.block_out_channels.len();
        if count == 0 {
            return Err(Error::new("encoder config has no block_out_channels"));
        }
        if self.spatial_factors.len() != count || self.temporal_factors.len() != count {
            return Err(Error::new(format!(
                "encoder config stage arrays disagree: {} channels, {} spatial, {} temporal",
                count,
                self.spatial_factors.len(),
                self.temporal_factors.len()
            )));
        }

        let mut width = self.block_out_channels[0];
        let mut stages = Vec::with_capacity(count);
        for index in 0..count {
            let out_channels = self.block_out_channels[index];
            let spatial_factor = self.spatial_factors[index];
            let temporal_factor = self.temporal_factors[index];
            if out_channels == 0 || (self.groups > 0 && !out_channels.is_multiple_of(self.groups)) {
                return Err(Error::new(format!(
                    "encoder stage {index}: block_out_channels ({out_channels}) must be a positive multiple of norm_num_groups ({})",
                    self.groups
                )));
            }
            if spatial_factor == 0 || temporal_factor == 0 {
                return Err(Error::new(format!(
                    "encoder stage {index}: spatial ({spatial_factor}) and temporal ({temporal_factor}) factors must be positive"
                )));
            }
            stages.push(DownStage {
                in_channels: width,
                out_channels,
                spatial_factor,
                temporal_factor,
            });
            width = out_channels;
        }
        Ok(stages)
    }

    /// The padding mode the padding operators take.
    fn padding(&self) -> usize {
        match self.padding_mode {
            PaddingMode::Reflect => padding::REFLECT,
            PaddingMode::Replicate => padding::REPLICATE,
        }
    }
}

/// A three-dimensional convolution, TF32 products allowed.
struct Convolution {
    weight: Tensor,
    bias: Tensor,
    window: Window,
}

impl Convolution {
    fn new(weights: &Weights<'_>, stride: [usize; 3]) -> Result<Self> {
        Ok(Self {
            weight: weights.at("weight").tensor(&[], Parallel::None)?,
            bias: weights.at("bias").tensor(&[], Parallel::None)?,
            window: Window {
                stride: stride.map(|step| step as u32),
                ..Window::UNIT
            },
        })
    }

    fn device_tensor(&self, values: &[f32], shape: &[usize]) -> Result<Tensor> {
        Tensor::host(values, shape)?.to_device(&self.weight)
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        conv(
            x,
            &self.weight,
            Some(&self.bias),
            self.window,
            false,
            ProductPrecision::Tf32,
        )
    }
}

/// A group normalization of each frame, its SiLU and the causal padding a convolution reads.
struct FrameNorm {
    weight: Tensor,
    bias: Tensor,
}

impl FrameNorm {
    fn new(weights: &Weights<'_>) -> Result<Self> {
        Ok(Self {
            weight: weights.at("weight").tensor(&[], Parallel::None)?,
            bias: weights.at("bias").tensor(&[], Parallel::None)?,
        })
    }

    fn forward(&self, x: &Tensor, config: &EncoderConfig) -> Result<Tensor> {
        made(|out| {
            call::<FrameNormPad>(FrameNormPadArgs {
                x,
                weight: &self.weight,
                bias: &self.bias,
                groups: config.groups,
                eps: config.eps,
                spatial: [1; 4],
                front: CAUSAL_FRONT,
                padding: config.padding(),
                out,
            })
        })
    }
}

/// A residual block of two normalized convolutions, and a projection of the shortcut when the
/// width changes.
struct ResnetBlock {
    norm1: FrameNorm,
    conv1: Convolution,
    norm2: FrameNorm,
    conv2: Convolution,
    shortcut: Option<Convolution>,
}

impl ResnetBlock {
    fn forward(&self, x: &Tensor, config: &EncoderConfig) -> Result<Tensor> {
        let hidden = self.conv1.forward(&self.norm1.forward(x, config)?)?;
        let update = self.conv2.forward(&self.norm2.forward(&hidden, config)?)?;
        drop(hidden);

        match &self.shortcut {
            Some(shortcut) => update.broadcast_add(&shortcut.forward(x)?),
            None => update.broadcast_add(x),
        }
    }
}

/// One stage of the encoder: its residual blocks and its downsampling.
struct DownBlock {
    resnets: Vec<ResnetBlock>,
    downsampler: Option<Convolution>,
    /// The pixels a spatial downsampling pads the bottom and the right with.
    edge: usize,
}

/// The causal padding of `x`: `front` frames, and `spatial` rows and columns
/// (`[top, bottom, left, right]`).
fn causal_pad(x: &Tensor, spatial: [usize; 4], front: usize, mode: usize) -> Result<Tensor> {
    made(|out| {
        call::<CausalPad>(CausalPadArgs {
            x,
            spatial,
            front,
            padding: mode,
            out,
        })
    })
}

/// The video VAE's encoder.
pub(crate) struct VideoEncoder {
    conv_in: Convolution,
    down_blocks: Vec<DownBlock>,
    norm_out: FrameNorm,
    conv_out: Convolution,
    quant_conv: Convolution,
    latents_mean: Tensor,
    latents_std: Tensor,
    config: EncoderConfig,
}

impl VideoEncoder {
    /// The encoder at `weights` (the VAE's directory).
    pub(crate) fn new(config: EncoderConfig, weights: &Weights<'_>) -> Result<Self> {
        let encoder = weights.at("encoder");
        let mut down_blocks = Vec::new();
        for (index, spec) in config.stages()?.into_iter().enumerate() {
            let stage = encoder.at("down_blocks").at(index);
            let resnets = (0..config.layers_per_block)
                .map(|block| {
                    let resnet = stage.at("resnets").at(block);
                    let from = if block == 0 {
                        spec.in_channels
                    } else {
                        spec.out_channels
                    };
                    Ok(ResnetBlock {
                        norm1: FrameNorm::new(&resnet.at("norm1"))?,
                        conv1: Convolution::new(&resnet.at("conv1"), [1; 3])?,
                        norm2: FrameNorm::new(&resnet.at("norm2"))?,
                        conv2: Convolution::new(&resnet.at("conv2"), [1; 3])?,
                        shortcut: (from != spec.out_channels)
                            .then(|| Convolution::new(&resnet.at("conv_shortcut"), [1; 3]))
                            .transpose()?,
                    })
                })
                .collect::<Result<Vec<_>>>()?;

            // A stage whose strides are all one has no convolution, and only a stride of two
            // pads the bottom and the right.
            let (space, time) = (spec.spatial_factor, spec.temporal_factor);
            let downsampler = (space * time > 1)
                .then(|| {
                    Convolution::new(
                        &stage.at("downsamplers").at(0).at("conv"),
                        [time, space, space],
                    )
                })
                .transpose()?;
            down_blocks.push(DownBlock {
                resnets,
                downsampler,
                edge: usize::from(space == 2),
            });
        }

        let conv_in = Convolution::new(&encoder.at("conv_in"), [1; 3])?;
        let channels = config.latent_channels;
        let statistic = |values: &[f32]| -> Result<Tensor> {
            conv_in.device_tensor(values, &[channels, 1, 1, 1])
        };

        Ok(Self {
            latents_mean: statistic(&config.latents_mean)?,
            latents_std: statistic(&config.latents_std)?,
            down_blocks,
            norm_out: FrameNorm::new(&encoder.at("norm_out"))?,
            conv_out: Convolution::new(&encoder.at("conv_out"), [1; 3])?,
            quant_conv: Convolution::new(&weights.at("quant_conv"), [1; 3])?,
            conv_in,
            config,
        })
    }

    /// The moments of one tile of pixels, `[1, 3, frames, rows, columns]`.
    fn moments(&self, pixels: &Tensor) -> Result<Tensor> {
        let config = &self.config;
        let padded = causal_pad(pixels, [1; 4], CAUSAL_FRONT, config.padding())?;
        let mut hidden = self.conv_in.forward(&padded)?;
        drop(padded);

        for block in &self.down_blocks {
            for resnet in &block.resnets {
                hidden = resnet.forward(&hidden, config)?;
            }
            if let Some(conv) = &block.downsampler {
                let edge = block.edge;
                let padded =
                    causal_pad(&hidden, [0, edge, 0, edge], CAUSAL_FRONT, config.padding())?;
                hidden = conv.forward(&padded)?;
            }
        }
        let encoded = self
            .conv_out
            .forward(&self.norm_out.forward(&hidden, config)?)?;
        self.quant_conv.forward(&encoded)
    }

    /// The channels of a latent the encoder writes.
    pub(crate) fn latent_channels(&self) -> usize {
        self.config.latent_channels
    }

    /// The normalized latent of a condition's pixels, `[3, frames, height, width]` FP32:
    /// `[channels, latent frames, height / 16, width / 16]` FP32.
    pub(crate) fn encode(&self, pixels: &Tensor) -> Result<Tensor> {
        let spatial = 16;
        let channels = self.config.latent_channels;
        let &[in_channels, frames, height, width] = pixels.shape().as_slice() else {
            return Err(Error::new(
                "a condition's pixels are [channels, frames, height, width]",
            ));
        };
        if in_channels != self.config.in_channels {
            return Err(Error::new(format!(
                "condition pixels have {in_channels} channels, but vae/config.json declares \
                 in_channels={}",
                self.config.in_channels
            )));
        }
        let rows = tile_ranges(height, spatial, spatial);
        let columns = tile_ranges(width, spatial, spatial);
        let (rows_text, columns_text) = (ranges_text(&rows), ranges_text(&columns));

        let mut clips = Vec::new();
        for span in clips_of(frames) {
            let clip = pixels.narrow(1, span.0, span.1)?;

            let mut tiles = Vec::new();
            for row in &rows {
                for column in &columns {
                    let tile = clip
                        .narrow(2, row.start * spatial, row.len() * spatial)?
                        .narrow(3, column.start * spatial, column.len() * spatial)?;
                    let shape = tile.shape();
                    let batched = tile.reshape(&[1, shape[0], shape[1], shape[2], shape[3]])?;
                    tiles.push(self.moments(&batched)?);
                }
            }
            let stacked = concat(&tiles.iter().collect::<Vec<_>>(), 0)?;
            drop(tiles);

            let stitched = made(|out| {
                call::<StitchTiles>(StitchTilesArgs {
                    rasters: &stacked,
                    rows: &rows_text,
                    columns: &columns_text,
                    out,
                })
            })?;
            clips.push(stitched);
        }

        // The posterior of the whole condition: its mean and its clamped log-variance.
        let moments = concat(&clips.iter().collect::<Vec<_>>(), 1)?;
        drop(clips);
        let mean = moments.narrow(0, 0, channels)?;
        let log_variance = moments.narrow(0, channels, channels)?.clamp(-30.0, 20.0)?;
        let std = log_variance.affine(0.5, 0.0)?.unary(Unary::Exp)?;

        // The sample, rounded through FP16 as a step of its own, then the latent space's
        // normalization in FP32.
        let noise = made(|out| {
            call::<PhiloxNormalLike>(PhiloxNormalLikeArgs {
                like: &mean,
                seed_low: POSTERIOR_SEED as u32 as usize,
                seed_high: (POSTERIOR_SEED >> 32) as usize,
                offset: 0,
                out,
            })
        })?;
        let sample = noise
            .broadcast_mul(&std)?
            .broadcast_add(&mean)?
            .to_dtype(DType::F16)?
            .to_dtype(DType::F32)?;

        sample
            .broadcast_sub(&self.latents_mean)?
            .broadcast_div(&self.latents_std)
    }
}

/// Ranges as an operator's text argument.
fn ranges_text(ranges: &[std::ops::Range<usize>]) -> String {
    ranges
        .iter()
        .map(|range| format!("{}..{}", range.start, range.end))
        .collect::<Vec<_>>()
        .join(",")
}

/// The clips of the frame rule a condition of `frames` frames is encoded in: each clip's first
/// frame and frames.
fn clips_of(frames: usize) -> Vec<(usize, usize)> {
    let clip = FRAMES.clip_frames as usize;
    let mut spans = Vec::new();
    let mut first = 0;
    while first < frames {
        let length = clip.min(frames - first);
        spans.push((first, length));
        first += length;
    }
    spans
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_config(
        channels: Vec<usize>,
        spatial: Vec<usize>,
        temporal: Vec<usize>,
    ) -> EncoderConfig {
        EncoderConfig {
            in_channels: 3,
            block_out_channels: channels,
            layers_per_block: 2,
            spatial_factors: spatial,
            temporal_factors: temporal,
            groups: 32,
            eps: 1e-6,
            padding_mode: PaddingMode::Replicate,
            latent_channels: 16,
            latents_mean: vec![0.0; 16],
            latents_std: vec![1.0; 16],
        }
    }

    #[test]
    fn stages_pair_widths_and_downsampling_factors() {
        let config = sample_config(vec![128, 256, 512], vec![2, 2, 1], vec![1, 2, 1]);
        let stages = config.stages().expect("valid stages");
        assert_eq!(
            stages,
            vec![
                DownStage {
                    in_channels: 128,
                    out_channels: 128,
                    spatial_factor: 2,
                    temporal_factor: 1,
                },
                DownStage {
                    in_channels: 128,
                    out_channels: 256,
                    spatial_factor: 2,
                    temporal_factor: 2,
                },
                DownStage {
                    in_channels: 256,
                    out_channels: 512,
                    spatial_factor: 1,
                    temporal_factor: 1,
                },
            ]
        );
    }

    #[test]
    fn stages_reject_empty_and_mismatched_stage_arrays() {
        let empty = sample_config(vec![], vec![], vec![]);
        assert!(empty.stages().is_err());

        let mismatched_spatial = sample_config(vec![128, 256], vec![2], vec![1, 2]);
        assert!(mismatched_spatial.stages().is_err());

        let mismatched_temporal = sample_config(vec![128, 256], vec![2, 2], vec![1]);
        assert!(mismatched_temporal.stages().is_err());

        let zero_factor = sample_config(vec![128, 256], vec![2, 0], vec![1, 2]);
        assert!(zero_factor.stages().is_err());
    }

    #[test]
    fn validate_rejects_invalid_scalar_and_stat_bounds() {
        let base = sample_config(vec![128, 256], vec![2, 2], vec![1, 2]);
        assert!(base.validate().is_ok());

        let mut bad_groups = base.clone();
        bad_groups.groups = 0;
        assert!(bad_groups.validate().is_err());

        let mut bad_eps = base.clone();
        bad_eps.eps = 0.0;
        assert!(bad_eps.validate().is_err());

        let mut bad_div = base.clone();
        bad_div.block_out_channels = vec![100, 256];
        assert!(bad_div.validate().is_err());

        let mut bad_std = base.clone();
        bad_std.latents_std[0] = 0.0;
        assert!(bad_std.validate().is_err());
    }
}

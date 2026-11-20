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

use layers::ops::{
    Affine, AffineArgs, CausalPad, CausalPadArgs, Clamp, ClampArgs, Conv3d, Conv3dArgs, Exp,
    ExpArgs, FrameNormPad, FrameNormPadArgs, PhiloxNormalLike, PhiloxNormalLikeArgs, StitchTiles,
    StitchTilesArgs, padding, precision,
};
use layers::prelude::*;
use serde_json::Value;

use crate::config::FRAMES;
use crate::vae::tile_ranges;

/// The frames a causal convolution pads in front of the first.
const CAUSAL_FRONT: usize = 2;

/// The seed every condition's posterior is sampled under: the reference runtime's.
const POSTERIOR_SEED: u64 = 42;

/// A tensor the operator `launch` binds.
fn made(launch: impl FnOnce(&mut Tensor) -> Result<()>) -> Result<Tensor> {
    let mut out = Tensor::unbound();
    launch(&mut out)?;
    Ok(out)
}

/// What the encoder reads of `vae/config.json`.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct EncoderConfig {
    block_out_channels: Vec<usize>,
    layers_per_block: usize,
    spatial_factors: Vec<usize>,
    temporal_factors: Vec<usize>,
    groups: usize,
    eps: f32,
    padding: usize,
    latent_channels: usize,
    latents_mean: Vec<f32>,
    latents_std: Vec<f32>,
}

impl EncoderConfig {
    pub(crate) fn read(checkpoint: &Checkpoint) -> Result<Self> {
        let file = "vae/config.json";
        let value: Value = serde_json::from_slice(&checkpoint.file(file)?)?;
        let field = |name: &str| -> Result<&Value> {
            value
                .get(name)
                .ok_or_else(|| Error::new(format!("{file} states no `{name}`")))
        };
        let counts = |name: &str| -> Result<Vec<usize>> {
            Ok(field(name)?
                .as_array()
                .map(|counts| {
                    counts
                        .iter()
                        .filter_map(Value::as_u64)
                        .map(|count| count as usize)
                        .collect()
                })
                .unwrap_or_default())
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
        let padding = match field("spatial_padding_mode")?.as_str() {
            Some("reflect") => padding::REFLECT,
            Some("replicate") => padding::REPLICATE,
            other => return Err(Error::new(format!("{file} states the padding {other:?}"))),
        };

        Ok(Self {
            block_out_channels: counts("block_out_channels")?,
            layers_per_block: field("layers_per_block")?.as_u64().unwrap_or(0) as usize,
            spatial_factors: counts("spatial_downsample_factors")?,
            temporal_factors: counts("temporal_downsample_factors")?,
            groups: field("norm_num_groups")?.as_u64().unwrap_or(0) as usize,
            eps: field("norm_eps")?.as_f64().unwrap_or(0.0) as f32,
            padding,
            latent_channels: field("latent_channels")?.as_u64().unwrap_or(0) as usize,
            latents_mean: statistics("latents_mean")?,
            latents_std: statistics("latents_std")?,
        })
    }
}

/// A three-dimensional convolution, TF32 products allowed.
struct Convolution {
    weight: Tensor,
    bias: Tensor,
    stride: [usize; 3],
}

impl Convolution {
    fn new(weights: &Weights<'_>, stride: [usize; 3]) -> Result<Self> {
        Ok(Self {
            weight: weights.at("weight").tensor(&[], Parallel::None)?,
            bias: weights.at("bias").tensor(&[], Parallel::None)?,
            stride,
        })
    }

    fn device_tensor(&self, values: &[f32], shape: &[usize]) -> Result<Tensor> {
        Tensor::host(values, shape)?.to_device(&self.weight)
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let [t, h, w] = self.stride;
        let config = format!("{t},{h},{w};0,0,0;1,1,1");
        made(|out| {
            call::<Conv3d>(Conv3dArgs {
                x,
                weight: &self.weight,
                bias: &self.bias,
                config: &config,
                groups: 1,
                precision: precision::TF32,
                out,
            })
        })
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
                spatial: "1,1,1,1",
                front: CAUSAL_FRONT,
                padding: config.padding,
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
/// (`"top,bottom,left,right"`).
fn causal_pad(x: &Tensor, spatial: &str, front: usize, mode: usize) -> Result<Tensor> {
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
        let mut width = config.block_out_channels[0];

        let mut down_blocks = Vec::new();
        for (index, &out) in config.block_out_channels.iter().enumerate() {
            let stage = encoder.at("down_blocks").at(index);
            let resnets = (0..config.layers_per_block)
                .map(|block| {
                    let resnet = stage.at("resnets").at(block);
                    let from = if block == 0 { width } else { out };
                    Ok(ResnetBlock {
                        norm1: FrameNorm::new(&resnet.at("norm1"))?,
                        conv1: Convolution::new(&resnet.at("conv1"), [1; 3])?,
                        norm2: FrameNorm::new(&resnet.at("norm2"))?,
                        conv2: Convolution::new(&resnet.at("conv2"), [1; 3])?,
                        shortcut: (from != out)
                            .then(|| Convolution::new(&resnet.at("conv_shortcut"), [1; 3]))
                            .transpose()?,
                    })
                })
                .collect::<Result<Vec<_>>>()?;

            // A stage whose strides are all one has no convolution, and only a stride of two
            // pads the bottom and the right.
            let (space, time) = (
                config.spatial_factors[index],
                config.temporal_factors[index],
            );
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
            width = out;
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
        let padded = causal_pad(pixels, "1,1,1,1", CAUSAL_FRONT, config.padding)?;
        let mut hidden = self.conv_in.forward(&padded)?;
        drop(padded);

        for block in &self.down_blocks {
            for resnet in &block.resnets {
                hidden = resnet.forward(&hidden, config)?;
            }
            if let Some(conv) = &block.downsampler {
                let edge = block.edge;
                let padded = causal_pad(
                    &hidden,
                    &format!("0,{edge},0,{edge}"),
                    CAUSAL_FRONT,
                    config.padding,
                )?;
                hidden = conv.forward(&padded)?;
            }
        }
        let encoded = self
            .conv_out
            .forward(&self.norm_out.forward(&hidden, config)?)?;
        self.quant_conv.forward(&encoded)
    }

    /// The normalized latent of a condition's pixels, `[3, frames, height, width]` FP32:
    /// `[channels, latent frames, height / 16, width / 16]` FP32.
    pub(crate) fn encode(&self, pixels: &Tensor) -> Result<Tensor> {
        let spatial = 16;
        let channels = self.config.latent_channels;
        let &[_, frames, height, width] = pixels.shape().as_slice() else {
            return Err(Error::new(
                "a condition's pixels are [channels, frames, height, width]",
            ));
        };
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
        let log_variance = made(|out| {
            call::<Clamp>(ClampArgs {
                x: &moments.narrow(0, channels, channels)?,
                low: -30.0,
                high: 20.0,
                out,
            })
        })?;
        let halved = made(|out| {
            call::<Affine>(AffineArgs {
                x: &log_variance,
                mul: 0.5,
                add: 0.0,
                out,
            })
        })?;
        let std = made(|out| call::<Exp>(ExpArgs { x: &halved, out }))?;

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

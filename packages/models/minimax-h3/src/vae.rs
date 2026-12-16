//! The video VAE's decoder: a non-causal ViT that turns a clip of latents into frames (the
//! reference's `ViT3DDecoder`, `vae_vit.py`).
//!
//! `post_quant_conv` projects the restored latent channels, `proj_in` embeds each latent voxel as
//! one token, the learned register tokens and one zero token trail the voxels, the blocks attend
//! over the whole sequence, and `proj_out` writes each voxel's block of pixels. A raster wider
//! than one tile is decoded in overlapping 256-pixel tiles, each a sequence of its own, and the
//! tiles are faded over their seams.
//!
//! The reference runs the decoder under FP16 autocast: the projections are FP16, the residual
//! stream, the register tokens, the norms and their scales FP32, the latents restored in FP32.

use std::ops::Range;

use hlse::compute::collective;
use hlse::mesh::{Axis, Split};
use hlse::primitives::{RgbBytes, RgbBytesArgs};
use layers::nn::{Linear, Rotary};
use layers::ops::{
    DenseAttentionVarlen, DenseAttentionVarlenArgs, Gemm, GemmArgs, GridPositions,
    GridPositionsArgs, QkNormRope, QkNormRopeArgs, RmsNormAs, RmsNormAsArgs,
    ScaledResidualLayerNorm, ScaledResidualLayerNormArgs, ScaledResidualRmsNorm,
    ScaledResidualRmsNormArgs, StitchTiles, StitchTilesArgs, ValueFirstSwiglu,
    ValueFirstSwigluArgs, made,
};
use layers::prelude::*;
use layers::quantization::Quantization;
use serde::Deserialize;

use crate::config::sidecar;
use crate::request::FRAMES;

/// The decoder's projections compute in FP16, its stream in FP32.
const ACTIVATION: DType = DType::F16;

/// The element type of a decoded raster ([`VideoDecoder::raster`]): the decoder's activations'.
pub(crate) const RASTER: DType = ACTIVATION;

/// The ImageNet statistics the video VAE's pixels are normalized by, each channel's mean and
/// deviation in RGB order: what a decoded raster is de-normalized by into bytes.
const PIXEL_MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const PIXEL_STD: [f32; 3] = [0.229, 0.224, 0.225];
const STREAM: DType = DType::F32;

/// The encoder's pixels of `frames`, a condition's decoded frames (`[frames, rows, columns, 3]`
/// 8-bit RGB): `[3, frames, rows, columns]` FP32, each byte scaled to `[0, 1]` and normalized by
/// the ImageNet statistics, the inverse of the decoder's packing ([`VideoDecoder::rgb`]).
pub(crate) fn normalized(frames: &Tensor) -> Result<Tensor> {
    let planes = frames
        .permute(&[3, 0, 1, 2])?
        .contiguous()?
        .to_dtype(DType::F32)?
        .affine(1.0 / 255.0, 0.0)?;
    let channels = [PIXEL_MEAN.len(), 1, 1, 1];
    let mean = Tensor::host(&PIXEL_MEAN, &channels)?.to_device(frames)?;
    let std = Tensor::host(&PIXEL_STD, &channels)?.to_device(frames)?;
    planes.broadcast_sub(&mean)?.broadcast_div(&std)
}

/// The tiles a raster is decoded in: 256-pixel tiles whose neighbours share at least 64 pixels.
const TILE: usize = 256;
const TILE_OVERLAP: usize = 64;

/// The video VAE's configuration, `vae/config.json`: what the decoder reads of it.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct VideoVaeConfig {
    pub(crate) out_channels: u32,
    pub(crate) latent_channels: u32,
    pub(crate) spatial: u32,
    pub(crate) temporal: u32,
    pub(crate) layers: u32,
    pub(crate) heads: u32,
    pub(crate) head_dim: u32,
    pub(crate) ffn_mult: u32,
    pub(crate) registers: u32,
    pub(crate) rope_theta: f32,
    pub(crate) rotated: u32,
    pub(crate) eps: f32,
    pub(crate) latents_mean: Vec<f32>,
    pub(crate) latents_std: Vec<f32>,
}

/// The fields of `vae/config.json` the decoder reads.
#[derive(Deserialize)]
struct VideoVaeFile {
    out_channels: u32,
    latent_channels: u32,
    /// The encoder's downsampling factors, whose products the decoder upsamples by: one where
    /// the file states none.
    spatial_downsample_factors: Option<Vec<u32>>,
    temporal_downsample_factors: Option<Vec<u32>>,
    decoder_num_layers: u32,
    decoder_num_attention_heads: u32,
    decoder_attention_head_dim: u32,
    decoder_ffn_mult: u32,
    decoder_num_register_tokens: u32,
    decoder_rope_theta: f32,
    /// The share of a head's channels the decoder's rotary embedding turns.
    decoder_rope_dim_ratio: f32,
    decoder_norm_eps: f32,
    #[serde(default)]
    latents_mean: Vec<f32>,
    #[serde(default)]
    latents_std: Vec<f32>,
    #[serde(default)]
    clip_length: Option<u32>,
    #[serde(default)]
    token_drop: Option<u32>,
}

impl TryFrom<VideoVaeFile> for VideoVaeConfig {
    type Error = Error;

    fn try_from(file: VideoVaeFile) -> Result<Self> {
        let product = |name: &str, factors: Option<Vec<u32>>| -> Result<u32> {
            let Some(factors) = factors else {
                return Ok(1);
            };
            if factors.contains(&0) {
                return Err(Error::new(format!(
                    "vae/config.json: {name} contains a zero factor"
                )));
            }
            factors
                .into_iter()
                .try_fold(1u32, |acc, f| acc.checked_mul(f))
                .ok_or_else(|| Error::new(format!("vae/config.json: {name} product overflows u32")))
        };
        let spatial = product(
            "spatial_downsample_factors",
            file.spatial_downsample_factors,
        )?;
        let temporal = product(
            "temporal_downsample_factors",
            file.temporal_downsample_factors,
        )?;

        for (name, value) in [
            ("out_channels", file.out_channels),
            ("latent_channels", file.latent_channels),
            ("decoder_num_layers", file.decoder_num_layers),
            (
                "decoder_num_attention_heads",
                file.decoder_num_attention_heads,
            ),
            (
                "decoder_attention_head_dim",
                file.decoder_attention_head_dim,
            ),
            ("decoder_ffn_mult", file.decoder_ffn_mult),
        ] {
            if value == 0 {
                return Err(Error::new(format!(
                    "vae/config.json: {name} must be positive"
                )));
            }
        }
        if !file.decoder_rope_theta.is_finite() || file.decoder_rope_theta <= 0.0 {
            return Err(Error::new(format!(
                "vae/config.json: decoder_rope_theta ({}) must be finite and positive",
                file.decoder_rope_theta
            )));
        }
        if !file.decoder_norm_eps.is_finite() || file.decoder_norm_eps <= 0.0 {
            return Err(Error::new(format!(
                "vae/config.json: decoder_norm_eps ({}) must be finite and positive",
                file.decoder_norm_eps
            )));
        }
        if !file.decoder_rope_dim_ratio.is_finite()
            || !(0.0..=1.0).contains(&file.decoder_rope_dim_ratio)
            || file.decoder_rope_dim_ratio == 0.0
        {
            return Err(Error::new(format!(
                "vae/config.json: decoder_rope_dim_ratio ({}) must be in (0, 1]",
                file.decoder_rope_dim_ratio
            )));
        }
        let rotated = (f64::from(file.decoder_attention_head_dim)
            * f64::from(file.decoder_rope_dim_ratio))
        .round() as u32;
        if rotated == 0 || rotated > file.decoder_attention_head_dim || !rotated.is_multiple_of(2) {
            return Err(Error::new(format!(
                "vae/config.json: rotated head channels ({rotated}) must be a positive even integer <= decoder_attention_head_dim ({})",
                file.decoder_attention_head_dim
            )));
        }
        if let Some(clip) = file.clip_length
            && clip != FRAMES.clip_frames
        {
            return Err(Error::new(format!(
                "vae/config.json states clip_length={clip}, expected {}",
                FRAMES.clip_frames
            )));
        }
        if let Some(drop) = file.token_drop
            && drop != FRAMES.token_drop()
        {
            return Err(Error::new(format!(
                "vae/config.json states token_drop={drop}, expected {}",
                FRAMES.token_drop()
            )));
        }
        let channels = file.latent_channels as usize;
        if !file.latents_mean.is_empty() && file.latents_mean.len() != channels {
            return Err(Error::new(format!(
                "vae/config.json: latents_mean length ({}) != latent_channels ({channels})",
                file.latents_mean.len()
            )));
        }
        if !file.latents_std.is_empty() && file.latents_std.len() != channels {
            return Err(Error::new(format!(
                "vae/config.json: latents_std length ({}) != latent_channels ({channels})",
                file.latents_std.len()
            )));
        }
        if file.latents_mean.iter().any(|v| !v.is_finite()) {
            return Err(Error::new(
                "vae/config.json: latents_mean contains non-finite value",
            ));
        }
        if file.latents_std.iter().any(|v| !v.is_finite() || *v <= 0.0) {
            return Err(Error::new(
                "vae/config.json: latents_std values must be finite and positive",
            ));
        }

        Ok(Self {
            out_channels: file.out_channels,
            latent_channels: file.latent_channels,
            spatial,
            temporal,
            layers: file.decoder_num_layers,
            heads: file.decoder_num_attention_heads,
            head_dim: file.decoder_attention_head_dim,
            ffn_mult: file.decoder_ffn_mult,
            registers: file.decoder_num_register_tokens,
            rope_theta: file.decoder_rope_theta,
            rotated,
            eps: file.decoder_norm_eps,
            latents_mean: file.latents_mean,
            latents_std: file.latents_std,
        })
    }
}

impl VideoVaeConfig {
    pub(crate) fn read(checkpoint: &Checkpoint) -> Result<Self> {
        sidecar::<VideoVaeFile>(checkpoint, "vae/config.json")?.try_into()
    }

    #[cfg(test)]
    pub(crate) fn parse_json(raw: &str) -> Result<Self> {
        let file: VideoVaeFile =
            serde_json::from_str(raw).map_err(|e| Error::new(format!("vae/config.json: {e}")))?;
        file.try_into()
    }
}

/// The ranges of a tile split of `length` cells into `TILE`-cell tiles aligned to `alignment`:
/// the fewest tiles whose minimum overlap covers the extent, the slack spread over the seams in
/// whole alignment steps, the first seams taking one step each.
fn split_tiles(length: usize, alignment: usize) -> Vec<Range<usize>> {
    if TILE >= length {
        return std::iter::once(0..length).collect();
    }
    let mut count = length.div_ceil(TILE);
    while TILE * count - TILE_OVERLAP * (count - 1) < length {
        count += 1;
    }

    let seams = count - 1;
    let mut overlaps = vec![TILE_OVERLAP; seams];
    let slack = TILE * count - TILE_OVERLAP * seams - length;
    for index in 0..slack / alignment {
        overlaps[index % seams] += alignment;
    }

    let mut tiles: Vec<Range<usize>> = std::iter::once(0..TILE).collect();
    let mut start = 0;
    for overlap in overlaps {
        start += TILE - overlap;
        tiles.push(start..start + TILE);
    }
    tiles
}

/// The tiles of a raster axis of `pixels`, in units of `unit` pixels.
pub(crate) fn tile_ranges(pixels: usize, spatial: usize, unit: usize) -> Vec<Range<usize>> {
    split_tiles(pixels, spatial)
        .into_iter()
        .map(|tile| tile.start / unit..tile.end / unit)
        .collect()
}

/// The voxel of every cell of a grid's tiles, tile after tile, each tile's frames, rows and
/// columns in order: a voxel in an overlap has an entry per tile that holds it.
pub(crate) fn tile_voxels(
    rows: &[Range<usize>],
    columns: &[Range<usize>],
    (frames, height, width): (usize, usize, usize),
) -> Vec<u32> {
    let mut voxels = Vec::new();
    for tile_rows in rows {
        for tile_columns in columns {
            for frame in 0..frames {
                for row in tile_rows.clone() {
                    for column in tile_columns.clone() {
                        voxels.push(((frame * height + row) * width + column) as u32);
                    }
                }
            }
        }
    }
    voxels
}

/// Ranges as an operator's text argument.
fn ranges_text(ranges: &[Range<usize>]) -> String {
    ranges
        .iter()
        .map(|range| format!("{}..{}", range.start, range.end))
        .collect::<Vec<_>>()
        .join(",")
}

/// One block of the decoder: an RMS-normalized bidirectional attention with biased projections,
/// each head's queries and keys normalized and rotated, and a packed SwiGLU, each update joining
/// the FP32 stream scaled by the block's learned vector.
struct DecoderBlock {
    norm1: Tensor,
    query: Linear,
    key: Linear,
    value: Linear,
    output: Linear,
    scale1: Tensor,
    norm2: Tensor,
    packed: Linear,
    down: Linear,
    scale2: Tensor,
    heads: usize,
    head_dim: usize,
    eps: f32,
}

impl DecoderBlock {
    fn new(
        config: &VideoVaeConfig,
        weights: &Weights<'_>,
        quantization: &Quantization,
    ) -> Result<Self> {
        let width = (config.heads * config.head_dim) as usize;
        let ffn = width * config.ffn_mult as usize;
        let square = |name: &str| -> Result<Linear> {
            Linear::biased(
                weights.at(name).with_dtype(ACTIVATION),
                quantization,
                width,
                width,
                Parallel::None,
            )
        };
        let vector = |name: &str| weights.at(name).tensor(&[width], Parallel::None);

        Ok(Self {
            norm1: vector("norm1.weight")?,
            query: square("attn.to_q")?,
            key: square("attn.to_k")?,
            value: square("attn.to_v")?,
            output: square("attn.to_out.0")?,
            scale1: vector("scale1")?,
            norm2: vector("norm2.weight")?,
            packed: Linear::biased(
                weights.at("ff.net.0.proj").with_dtype(ACTIVATION),
                quantization,
                width,
                2 * ffn,
                Parallel::None,
            )?,
            down: Linear::biased(
                weights.at("ff.net.2").with_dtype(ACTIVATION),
                quantization,
                ffn,
                width,
                Parallel::None,
            )?,
            scale2: vector("scale2")?,
            heads: config.heads as usize,
            head_dim: config.head_dim as usize,
            eps: config.eps,
        })
    }

    /// The block over the FP32 stream `hidden`, the update of the block before folded in by its
    /// scale (`pending`): the stream, the block's feed-forward update, and its residual scale.
    fn forward(
        &self,
        hidden: Tensor,
        pending: Option<(&Tensor, &Tensor)>,
        (cos, sin): (&Tensor, &Tensor),
        (offsets, sequence): (&Tensor, usize),
    ) -> Result<(Tensor, Tensor, &Tensor)> {
        let rows = hidden.len();
        let (normalized, hidden) = match pending {
            None => {
                let normalized = made(|out| {
                    call::<RmsNormAs>(RmsNormAsArgs {
                        x: &hidden,
                        weight: &self.norm1,
                        eps: self.eps,
                        dtype: hlse::abi::dtype_code(ACTIVATION) as usize,
                        out,
                    })
                })?;
                (normalized, hidden)
            }
            Some((update, scale)) => residual(&hidden, update, scale, &self.norm1, self.eps)?,
        };

        let headed = |projection: &Linear| -> Result<Tensor> {
            projection
                .forward(&normalized)?
                .reshape(&[rows, self.heads, self.head_dim])
        };
        let mut query = headed(&self.query)?;
        let mut key = headed(&self.key)?;
        let value = headed(&self.value)?;
        drop(normalized);

        let unbound = Tensor::unbound();
        call::<QkNormRope>(QkNormRopeArgs {
            query: Some(&mut query),
            key: &mut key,
            query_weight: &unbound,
            key_weight: &unbound,
            cos,
            sin,
            eps: self.eps,
            centred: false,
            interleaved: false,
        })?;
        let attended = made(|out| {
            call::<DenseAttentionVarlen>(DenseAttentionVarlenArgs {
                query: &query,
                key: &key,
                value: &value,
                query_offsets: offsets,
                key_offsets: offsets,
                max_kv_len: rows,
                max_seqlen_q: sequence,
                scale: (self.head_dim as f32).sqrt().recip(),
                causal: 0,
                out,
            })
        })?;
        drop((query, key, value));
        let attended = self
            .output
            .forward(&attended.reshape(&[rows, self.heads * self.head_dim])?)?;

        let (normalized, hidden) =
            residual(&hidden, &attended, &self.scale1, &self.norm2, self.eps)?;
        drop(attended);

        let packed = self.packed.forward(&normalized)?;
        let gated = made(|out| {
            call::<ValueFirstSwiglu>(ValueFirstSwigluArgs {
                value_gate: &packed,
                out,
            })
        })?;
        drop(packed);
        Ok((hidden, self.down.forward(&gated)?, &self.scale2))
    }
}

/// `hidden + scale · update` and its RMS normalization by `weight`: `(normalized, stream)`.
fn residual(
    hidden: &Tensor,
    update: &Tensor,
    scale: &Tensor,
    weight: &Tensor,
    eps: f32,
) -> Result<(Tensor, Tensor)> {
    let mut normalized = Tensor::unbound();
    let mut stream = Tensor::unbound();
    call::<ScaledResidualRmsNorm>(ScaledResidualRmsNormArgs {
        hidden,
        update,
        scale,
        weight,
        eps,
        normalized: &mut normalized,
        residual: &mut stream,
    })?;
    Ok((normalized, stream))
}

/// The video VAE's decoder.
pub(crate) struct VideoDecoder {
    latents_mean: Tensor,
    latents_std: Tensor,
    post_quant_conv: Tensor,
    post_quant_bias: Tensor,
    proj_in: Linear,
    register_tokens: Tensor,
    blocks: Vec<DecoderBlock>,
    norm_out: (Tensor, Tensor),
    proj_out: Linear,
    rotary: Rotary,
    config: VideoVaeConfig,
    /// This rank's share of each clip's tiles: the decoder block's all-gather split. A clip's
    /// tiles decode independently, so each rank of the block decodes its share and the rasters
    /// are gathered to every rank, which stitches them.
    tiles: Split,
}

impl VideoDecoder {
    /// The decoder at `weights` (the VAE's directory), decoding the share `tiles` of each
    /// clip's tiles.
    pub(crate) fn new(
        config: VideoVaeConfig,
        weights: &Weights<'_>,
        quantization: &Quantization,
        tiles: Split,
    ) -> Result<Self> {
        let decoder = weights.at("decoder");
        let channels = config.latent_channels as usize;
        let width = (config.heads * config.head_dim) as usize;

        // The latent statistics are host values of the configuration, kept on the device.
        let statistic = |values: &[f32], like: &Tensor| -> Result<Tensor> {
            Tensor::host(values, &[values.len()])?.to_device(like)
        };
        let patch =
            (config.out_channels * config.temporal * config.spatial * config.spatial) as usize;
        let post_quant = weights.at("post_quant_conv");
        let post_quant_conv = post_quant
            .at("weight")
            .tensor(&[], Parallel::None)?
            .reshape(&[channels, channels])?
            .to_dtype(ACTIVATION)?;

        let blocks = (0..config.layers)
            .map(|index| {
                DecoderBlock::new(
                    &config,
                    &decoder.at("transformer_blocks").at(index),
                    quantization,
                )
            })
            .collect::<Result<Vec<_>>>()?;

        Ok(Self {
            latents_mean: statistic(&config.latents_mean, &post_quant_conv)?,
            latents_std: statistic(&config.latents_std, &post_quant_conv)?,
            post_quant_bias: post_quant
                .at("bias")
                .tensor(&[channels], Parallel::None)?
                .to_dtype(ACTIVATION)?,
            post_quant_conv,
            proj_in: Linear::biased(
                decoder.at("proj_in").with_dtype(ACTIVATION),
                &Quantization::DENSE,
                channels,
                width,
                Parallel::None,
            )?,
            register_tokens: decoder
                .at("register_tokens")
                .tensor(&[], Parallel::None)?
                .reshape(&[config.registers as usize, width])?,
            blocks,
            norm_out: (
                decoder
                    .at("norm_out")
                    .at("weight")
                    .tensor(&[width], Parallel::None)?,
                decoder
                    .at("norm_out")
                    .at("bias")
                    .tensor(&[width], Parallel::None)?,
            ),
            proj_out: Linear::biased(
                decoder.at("proj_out").with_dtype(ACTIVATION),
                &Quantization::DENSE,
                width,
                patch,
                Parallel::None,
            )?,
            rotary: Rotary::repeated(config.rope_theta, config.rotated as usize, 3)?,
            config,
            tiles,
        })
    }

    /// The rows of a clip's latent block of `(frames, height, width)` latent cells: one per
    /// voxel of each of its tiles, a voxel in an overlap once per tile that holds it
    /// ([`Self::gather`]).
    pub(crate) fn block_rows(&self, (frames, height, width): (usize, usize, usize)) -> usize {
        let spatial = self.config.spatial as usize;
        let rows = tile_ranges(height * spatial, spatial, spatial);
        let columns = tile_ranges(width * spatial, spatial, spatial);

        tile_voxels(&rows, &columns, (frames, height, width)).len()
    }

    /// The latent channels of a block's row.
    pub(crate) fn latent_channels(&self) -> usize {
        self.config.latent_channels as usize
    }

    /// The extents of the raster a clip of `(frames, height, width)` latent cells decodes to
    /// ([`Self::decode`]): `[channels, frames, rows, columns]` in pixels, of [`RASTER`] elements.
    pub(crate) fn raster(&self, (frames, height, width): (usize, usize, usize)) -> [usize; 4] {
        let config = &self.config;
        [
            config.out_channels as usize,
            frames * config.temporal as usize,
            height * config.spatial as usize,
            width * config.spatial as usize,
        ]
    }

    /// Packs `frames`, a run of a decoded raster (`[3, frames, rows, columns]`, normalized by
    /// the ImageNet statistics the VAE's pixels are written in), into `out`, `[frames, rows,
    /// columns, 3]` 8-bit RGB, de-normalized and rounded as [`RgbBytes`] states.
    pub(crate) fn rgb(&self, frames: &Tensor, out: &mut Tensor) -> Result<()> {
        let mean = Tensor::host(&PIXEL_MEAN, &[PIXEL_MEAN.len()])?.to_device(frames)?;
        let std = Tensor::host(&PIXEL_STD, &[PIXEL_STD.len()])?.to_device(frames)?;

        call::<RgbBytes>(RgbBytesArgs {
            input: frames,
            mean: &mean,
            std: &std,
            out,
        })
    }

    /// The latent block of the clip starting at latent frame `first`, gathered from `trajectory`
    /// (`[channels, voxels]`) into `block` (`[rows, channels]`) in the order of the clip's
    /// tiles' voxels.
    pub(crate) fn gather(
        &self,
        (frames, height, width): (usize, usize, usize),
        trajectory: &Tensor,
        first: usize,
        block: &mut Tensor,
    ) -> Result<()> {
        let spatial = self.config.spatial as usize;
        let rows = tile_ranges(height * spatial, spatial, spatial);
        let columns = tile_ranges(width * spatial, spatial, spatial);
        let base = (first * height * width) as u32;
        let voxels: Vec<u32> = tile_voxels(&rows, &columns, (frames, height, width))
            .into_iter()
            .map(|voxel| voxel + base)
            .collect();

        let voxels = Tensor::host(&voxels, &[voxels.len()])?.to_device(trajectory)?;
        let gathered = trajectory.take(&voxels, 1)?.transpose(0, 1)?.contiguous()?;
        block.slice_set(&gathered, 0, 0)
    }

    /// Decodes a clip of `(frames, height, width)` latent cells from `latents`, `[rows,
    /// channels]` FP32 in the order of its tiles' voxels, into `video`, the clip's FP16
    /// `[channels, frames, height, width]` raster.
    pub(crate) fn decode(
        &self,
        (frames, height, width): (usize, usize, usize),
        latents: &Tensor,
        video: &mut Tensor,
    ) -> Result<()> {
        let config = &self.config;
        let (spatial, temporal) = (config.spatial as usize, config.temporal as usize);
        let out_channels = config.out_channels as usize;

        let rows = tile_ranges(height * spatial, spatial, 1);
        let columns = tile_ranges(width * spatial, spatial, 1);
        let all_tiles = rows.len() * columns.len();
        let tile = [frames, rows[0].len() / spatial, columns[0].len() / spatial];
        let voxels = tile.iter().product::<usize>();
        let suffix = config.registers as usize + 1;
        let sequence = voxels + suffix;

        // This rank's share of the clip's tiles: `tiles` of them from tile `first`, every rank
        // decoding as many (a share past the clip's last tile decodes zero latents, which the
        // gather below drops) so the gathered rasters are equal parts.
        let parts = self.tiles.parts.max(1) as usize;
        let tiles = all_tiles.div_ceil(parts);
        let first = (self.tiles.index as usize * tiles).min(all_tiles);
        let held = tiles.min(all_tiles - first);
        let own = latents.narrow(0, first * voxels, held * voxels)?;
        let latents = match held < tiles {
            false => own,
            true => {
                let missing = latents.zeros_on(
                    &[(tiles - held) * voxels, latents.shape()[1]],
                    latents.dtype(),
                )?;
                concat(&[&own, &missing], 0)?
            }
        };
        let latents = &latents;

        // The latents restore in FP32 and round once into the FP16 projections; the
        // post-quantization product rounds before its bias joins it.
        let restored = latents
            .broadcast_mul(&self.latents_std)?
            .broadcast_add(&self.latents_mean)?
            .to_dtype(ACTIVATION)?;
        // A product writes a temporary of its extents, `[rows, output channels]`.
        let mut product = Tensor::temporary(
            &[restored.shape()[0], self.post_quant_conv.shape()[0]],
            ACTIVATION,
        );
        call::<Gemm>(GemmArgs::nxk(
            &restored,
            &self.post_quant_conv,
            &mut product,
        ))?;
        let quantized = product.broadcast_add(&self.post_quant_bias)?;
        drop(product);
        drop(restored);
        let embedded = self.proj_in.forward(&quantized)?;
        drop(quantized);

        // A tile's sequence is its voxels, the register tokens and one zero token; the FP32
        // registers promote the stream to FP32.
        let hidden_width = self.register_tokens.shape()[1];
        let registers = suffix - 1;
        let voxel_rows = embedded
            .to_dtype(STREAM)?
            .reshape(&[tiles, voxels, hidden_width])?;
        let register_rows = self
            .register_tokens
            .reshape(&[1, registers, hidden_width])?
            .broadcast_as(&[tiles, registers, hidden_width])?;
        let zero_rows = latents.zeros_on(&[tiles, 1, hidden_width], STREAM)?;
        let mut hidden = concat(&[&voxel_rows, &register_rows, &zero_rows], 1)?
            .reshape(&[tiles * sequence, hidden_width])?;
        drop((voxel_rows, register_rows, zero_rows, embedded));

        // One tile's token positions (the voxels' cell centres, each axis normalized to
        // `[-1, 1)` over the tile and scaled to an angle by 2π, then zeros for the trailing
        // tokens) and the row offsets of the tiles' sequences.
        let grid = made(|out| {
            call::<GridPositions>(GridPositionsArgs {
                frames,
                height: tile[1],
                width: tile[2],
                scale: std::f32::consts::TAU,
                out,
            })
        })?;
        let trailing = Tensor::host(&vec![0.0_f32; 3 * suffix], &[3, suffix])?;
        let positions = concat(&[&grid, &trailing], 1)?.to_device(latents)?;
        let offsets: Vec<u32> = (0..=tiles as u32)
            .map(|tile| tile * sequence as u32)
            .collect();
        let offsets = Tensor::host(&offsets, &[offsets.len()])?.to_device(latents)?;

        // Every tile reads the same positions: one tile's factors, repeated over the tiles.
        let (cos, sin) = self.rotary.forward(&positions)?;
        let pairs = cos.shape()[1];
        let over_tiles = |table: Tensor| -> Result<Tensor> {
            table
                .reshape(&[1, sequence, pairs])?
                .broadcast_as(&[tiles, sequence, pairs])?
                .reshape(&[tiles * sequence, pairs])
        };
        let (cos, sin) = (over_tiles(cos)?, over_tiles(sin)?);

        // Each block folds its predecessor's scaled update into its first normalization, and the
        // final normalization folds the last block's.
        let mut pending: Option<(Tensor, &Tensor)> = None;
        for block in &self.blocks {
            let (stream, update, scale) = block.forward(
                hidden,
                pending.as_ref().map(|(update, scale)| (update, *scale)),
                (&cos, &sin),
                (&offsets, sequence),
            )?;
            hidden = stream;
            pending = Some((update, scale));
        }
        let (update, scale) =
            pending.ok_or_else(|| Error::new("the video decoder has no transformer block"))?;
        let normalized = made(|out| {
            call::<ScaledResidualLayerNorm>(ScaledResidualLayerNormArgs {
                hidden: &hidden,
                update: &update,
                scale,
                weight: &self.norm_out.0,
                bias: &self.norm_out.1,
                eps: config.eps,
                out,
            })
        })?;
        drop((hidden, update));

        // Each voxel token's block of pixels laid out as its tile's raster; the trailing tokens
        // decode to nothing.
        let tokens = self.proj_out.forward(&normalized)?;
        let patch = tokens.width();
        let tokens = tokens
            .reshape(&[tiles, sequence, patch])?
            .narrow(1, 0, voxels)?;
        let [frames, tile_height, tile_width] = tile;
        let rasters = tokens
            .reshape(&[
                tiles,
                frames,
                tile_height * tile_width,
                out_channels,
                temporal,
                spatial * spatial,
            ])?
            .permute(&[0, 3, 1, 4, 2, 5])?
            .reshape(&[
                tiles * out_channels * frames * temporal,
                tile_height,
                tile_width,
                spatial,
                spatial,
            ])?
            .permute(&[0, 1, 3, 2, 4])?
            .reshape(&[
                tiles,
                out_channels,
                frames * temporal,
                tile_height * spatial,
                tile_width * spatial,
            ])?;

        // Every rank's share, in tile order, on every rank of the split.
        let rasters = match parts {
            1 => rasters,
            _ => {
                let part = rasters.contiguous()?;
                let mut shape = part.shape();
                shape[0] *= parts;
                let mut gathered = Tensor::temporary(&shape, part.dtype());
                collective::all_gather(Axis::Gather, &part, &mut gathered)?;
                gathered.narrow(0, 0, all_tiles)?
            }
        };

        // The tiles fade over their seams in FP16 and are set in place.
        let (rows, columns) = (ranges_text(&rows), ranges_text(&columns));
        let stitched = made(|out| {
            call::<StitchTiles>(StitchTilesArgs {
                rasters: &rasters,
                rows: &rows,
                columns: &columns,
                out,
            })
        })?;
        video.slice_set(&stitched.contiguous()?, 0, 0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn valid_vae_json() -> serde_json::Value {
        serde_json::json!({
            "out_channels": 3,
            "latent_channels": 24,
            "spatial_downsample_factors": [2, 2, 2, 2, 1, 1],
            "temporal_downsample_factors": [1, 2, 2, 1, 1, 1],
            "decoder_num_layers": 36,
            "decoder_num_attention_heads": 32,
            "decoder_attention_head_dim": 64,
            "decoder_ffn_mult": 4,
            "decoder_num_register_tokens": 4,
            "decoder_rope_theta": 100.0,
            "decoder_rope_dim_ratio": 0.75,
            "decoder_norm_eps": 1e-5,
            "clip_length": 17,
            "token_drop": 3,
            "latents_mean": vec![0.0_f32; 24],
            "latents_std": vec![1.0_f32; 24]
        })
    }

    #[test]
    fn video_vae_config_validates_bounds_and_clip_contract() {
        let file: VideoVaeFile = serde_json::from_value(valid_vae_json()).expect("valid vae json");
        let cfg = VideoVaeConfig::try_from(file).expect("valid vae config");
        assert_eq!(cfg.spatial, 16);
        assert_eq!(cfg.temporal, 4);
        assert_eq!(cfg.rotated, 48);

        for (field, bad) in [
            ("out_channels", serde_json::json!(0)),
            ("latent_channels", serde_json::json!(0)),
            ("spatial_downsample_factors", serde_json::json!([2, 0, 2])),
            ("decoder_rope_dim_ratio", serde_json::json!(0.0)),
            ("decoder_rope_dim_ratio", serde_json::json!(1.2)),
            ("decoder_norm_eps", serde_json::json!(0.0)),
            ("clip_length", serde_json::json!(16)),
            ("token_drop", serde_json::json!(2)),
            ("latents_std", serde_json::json!(vec![0.0_f32; 24])),
        ] {
            let mut mutated = valid_vae_json();
            mutated[field] = bad;
            let parsed: VideoVaeFile = serde_json::from_value(mutated).expect("json");
            assert!(
                VideoVaeConfig::try_from(parsed).is_err(),
                "expected VideoVaeConfig to reject {field}"
            );
        }
    }
}

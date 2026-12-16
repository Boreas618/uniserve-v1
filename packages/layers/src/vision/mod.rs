//! The Qwen3-VL vision tower as package code: Qwen3-VL's ViT, whose merged patch rows replace a
//! prompt's image placeholders, and whose DeepStack features (a tower that states them) join a
//! language model's first layers.
//!
//! ```text
//! hidden   = patch_embed(pixels) + position_embedding(grid)   the table bilinearly sampled
//! block i:   hidden += attn(norm1(hidden))     bidirectional within a frame, 2-d RoPE
//!            hidden += fc2(gelu_tanh(fc1(norm2(hidden))))
//! features = [merger(hidden), deepstack_merger_k(hidden after block k)...]
//! ```
//!
//! The module tree is vLLM's `Qwen3_VisionTransformer` (`vllm/model_executor/models/
//! qwen3_vl.py`) and transformers' `Qwen3VLVisionModel`. A grid's patch coordinates, the position
//! table's taps and weights and the frames' offsets are host arithmetic over the grid.
//!
//! A causal language model that takes images declares the tower's output as a context keyed by
//! content, one row of its width a position, and serves two calls of the base with it:
//!
//! | Call | What it computes | Here |
//! | --- | --- | --- |
//! | `encode` | One image's merged rows, from the frame the base decoded, into the context | [`VisionTower::encode`] |
//! | a prefill | The image rows in place of their placeholders' embeddings | [`place`] |
//!
//! Its processor renders the prompt and sizes each image from its probed dimensions
//! (`chat::Chat::render_with` + [`ImageRules::size`]); the frame's resize, normalization and patching are the encode's kernels on the
//! device (`resize_bicubic`, `patchify`), by the rules the checkpoint's image processor states.
//!
//! A model that computes a prompt whole (a text encoder) places its images itself, by the
//! prompt's coordinates ([`rope_index`]) and image rows ([`vision_rows`]).

mod rules;

pub use rules::{
    IMAGE_PAD, ImageBlock, ImageRules, ProcessorConfig, SAMPLE_FPS, VIDEO_PAD, VISION_END,
    VISION_START, VisionError, VisionGrid, block_coordinates, position_span, sample_frames,
};

use hlse::primitives::Unary;
use serde::Deserialize;

use crate::nn::{Linear, Rotary, RowLinear};
use crate::ops::{
    ApplyRotaryEmb, ApplyRotaryEmbArgs, DenseAttentionVarlen, DenseAttentionVarlenArgs,
    LayerNorm as LayerNormOp, LayerNormArgs, Patchify, PatchifyArgs, ResizeBicubic,
    ResizeBicubicArgs, made,
};
use crate::prelude::*;
use crate::quantization::Quantization;

/// Default normalization variance floor and rotary base of Hugging Face's `Qwen3VLVisionConfig`
/// when a checkpoint omits `layer_norm_eps` or `rope_theta` under `vision_config`.
const DEFAULT_LAYER_NORM_EPS: f32 = 1e-6;
const DEFAULT_ROPE_THETA: f32 = 10_000.0;

/// The function of a model that takes images which computes one image's rows into its context
/// keyed by content.
pub const ENCODE: &str = "encode";

/// The markup a Qwen chat template writes for one image part: a vision block of one
/// [`IMAGE_PAD`].
pub const IMAGE_MARKUP: &str = "<|vision_start|><|image_pad|><|vision_end|>";

/// The channels of a decoded frame: 8-bit RGB.
const CHANNELS: usize = 3;

/// What the tower reads of a configuration's `vision_config`, and the placeholder ids the
/// configuration states beside it.
#[derive(Clone, Debug, PartialEq)]
pub struct VisionConfig {
    depth: usize,
    hidden: usize,
    intermediate: usize,
    heads: usize,
    merge: usize,
    side: usize,
    in_channels: usize,
    temporal_patch_size: usize,
    patch_size: usize,
    layer_norm_eps: f32,
    rope_theta: f32,
    deepstack: Vec<usize>,
    /// The width of a merged row: the language model's.
    pub out_hidden: usize,
    /// The prompt's placeholder ids of an image's and a video's merged patches.
    pub image_token: u32,
    pub video_token: u32,
}

/// The fields of a configuration file [`VisionConfig::read`] reads: Hugging Face's
/// `Qwen3VLConfig`, its tower under `vision_config`.
#[derive(Deserialize)]
struct ConfigFile {
    vision_config: VisionFile,
    image_token_id: u32,
    video_token_id: u32,
}

/// `vision_config`: Hugging Face's `Qwen3VLVisionConfig`, whose defaults fill the fields a file
/// leaves out.
#[derive(Deserialize)]
struct VisionFile {
    depth: usize,
    hidden_size: usize,
    /// The MLP's width, four times the hidden width where the file states none.
    intermediate_size: Option<usize>,
    num_heads: usize,
    spatial_merge_size: usize,
    /// The learned position table's rows, a square grid of `side × side`.
    num_position_embeddings: usize,
    #[serde(default = "VisionFile::in_channels")]
    in_channels: usize,
    #[serde(default = "VisionFile::temporal_patch_size")]
    temporal_patch_size: usize,
    #[serde(default = "VisionFile::patch_size")]
    patch_size: usize,
    #[serde(default = "VisionFile::layer_norm_eps")]
    layer_norm_eps: f32,
    #[serde(default = "VisionFile::rope_theta")]
    rope_theta: f32,
    #[serde(default)]
    deepstack_visual_indexes: Vec<usize>,
    out_hidden_size: usize,
}

impl VisionFile {
    const fn in_channels() -> usize {
        3
    }

    const fn temporal_patch_size() -> usize {
        2
    }

    const fn patch_size() -> usize {
        16
    }

    const fn layer_norm_eps() -> f32 {
        DEFAULT_LAYER_NORM_EPS
    }

    const fn rope_theta() -> f32 {
        DEFAULT_ROPE_THETA
    }
}

impl VisionConfig {
    /// The tower the checkpoint's configuration file `file` states (`config.json` of a
    /// `*ForConditionalGeneration` checkpoint, a pipeline's `text_encoder/config.json`): its
    /// `vision_config` and its `image_token_id` and `video_token_id`.
    ///
    /// # Errors
    ///
    /// A file the checkpoint does not hold, or one that states no tower.
    pub fn read(checkpoint: &Checkpoint, file: &str) -> Result<Self> {
        Self::from_json(&checkpoint.file(file)?, file)
    }

    /// Parses a checkpoint configuration JSON document (`config.json` or
    /// `text_encoder/config.json`) into a validated [`VisionConfig`].
    pub fn from_json(bytes: &[u8], file: &str) -> Result<Self> {
        let stated: ConfigFile = serde_json::from_slice(bytes)
            .map_err(|error| Error::new(format!("{file}: {error}")))?;
        let vision = stated.vision_config;

        // `num_position_embeddings` is the row count of a square `side × side` position table.
        let side = vision.num_position_embeddings.isqrt();
        if side == 0 || side.checked_mul(side) != Some(vision.num_position_embeddings) {
            return Err(Error::new(format!(
                "{file}: vision_config.num_position_embeddings ({}) must be a positive perfect \
                 square",
                vision.num_position_embeddings
            )));
        }

        Ok(Self {
            depth: vision.depth,
            hidden: vision.hidden_size,
            intermediate: vision.intermediate_size.unwrap_or(4 * vision.hidden_size),
            heads: vision.num_heads,
            merge: vision.spatial_merge_size,
            side,
            in_channels: vision.in_channels,
            temporal_patch_size: vision.temporal_patch_size,
            patch_size: vision.patch_size,
            layer_norm_eps: vision.layer_norm_eps,
            rope_theta: vision.rope_theta,
            deepstack: vision.deepstack_visual_indexes,
            out_hidden: vision.out_hidden_size,
            image_token: stated.image_token_id,
            video_token: stated.video_token_id,
        })
    }

    /// The DeepStack features the tower writes beside its merged rows.
    pub fn deepstack(&self) -> usize {
        self.deepstack.len()
    }
}

/// `values` of a `[height, width]` grid in merge order: each `merge × merge` block's cells
/// together, blocks in raster order.
fn merge_order<T: Copy>(values: &[T], (height, width): (usize, usize), merge: usize) -> Vec<T> {
    let mut ordered = Vec::with_capacity(values.len());
    for block_row in 0..height / merge {
        for block_column in 0..width / merge {
            for row in 0..merge {
                for column in 0..merge {
                    let (row, column) = (block_row * merge + row, block_column * merge + column);
                    ordered.push(values[row * width + column]);
                }
            }
        }
    }
    ordered
}

/// The merged block of a grid `[time, height, width]` at the clock `origin`: `[3, rows]`
/// axis-major, each axis's index along its own extent of the block.
fn vision_block([time, height, width]: [usize; 3], merge: usize, origin: i32) -> [Vec<i32>; 3] {
    let (rows, columns) = (height / merge, width / merge);
    let mut block = [Vec::new(), Vec::new(), Vec::new()];
    for t in 0..time {
        for row in 0..rows {
            for column in 0..columns {
                block[0].push(t as i32 + origin);
                block[1].push(row as i32 + origin);
                block[2].push(column as i32 + origin);
            }
        }
    }
    block
}

/// The rotary coordinates `[3, tokens]` (axis-major) of a prompt whose vision placeholder runs
/// present `grids`, in order: text advances one clock step a token on every axis; a run of image
/// placeholders is one block that takes its grid whole, and a video's grid `[time, height,
/// width]` covers `time` runs of video placeholders, one time step `[1, height, width]` each,
/// since Qwen3-VL presents every temporal patch of a video behind a text timestamp of its own. A
/// block takes its grid's coordinates from the clock and advances it by its wider merged side
/// (`modeling_qwen3_vl.py`'s `get_rope_index`).
pub fn rope_index(ids: &[u32], grids: &[[usize; 3]], config: &VisionConfig) -> Result<Vec<i32>> {
    // The kind of a token's run: text, image placeholders or video placeholders.
    let kind = |id: u32| match id {
        id if id == config.image_token => 1,
        id if id == config.video_token => 2,
        _ => 0,
    };
    let mut grids = grids.iter();
    let mut axes = [Vec::new(), Vec::new(), Vec::new()];
    let mut origin = 0_i32;
    // The time steps of the video grid being presented that have no run yet, and its frame.
    let (mut steps, mut frame) = (0, (0, 0));

    for run in ids.chunk_by(|left, right| kind(*left) == kind(*right)) {
        if kind(run[0]) == 0 {
            for axis in &mut axes {
                axis.extend(origin..origin + run.len() as i32);
            }
            origin += run.len() as i32;
            continue;
        }
        let missing = || Error::new("a vision placeholder run has no grid");
        let grid = match kind(run[0]) {
            1 => *grids.next().ok_or_else(missing)?,
            _ => {
                if steps == 0 {
                    let [time, height, width] = *grids.next().ok_or_else(missing)?;
                    (steps, frame) = (time, (height, width));
                }
                steps -= 1;
                [1, frame.0, frame.1]
            }
        };
        let block = vision_block(grid, config.merge, origin);
        if block[0].len() != run.len() {
            return Err(Error::new(format!(
                "a placeholder run of {} tokens for a grid of {grid:?}",
                run.len()
            )));
        }
        for (axis, values) in axes.iter_mut().zip(block) {
            axis.extend(values);
        }
        origin += (grid[1].max(grid[2]) / config.merge) as i32;
    }
    if grids.next().is_some() || steps != 0 {
        return Err(Error::new("a vision grid has no placeholder run"));
    }
    Ok(axes.concat())
}

/// The prompt rows an image's merged patches replace.
pub fn vision_rows(ids: &[u32], config: &VisionConfig) -> Vec<u32> {
    (0_u32..)
        .zip(ids)
        .filter(|(_, id)| **id == config.image_token || **id == config.video_token)
        .map(|(row, _)| row)
        .collect()
}

/// `steps` points from 0 to `end` as the reference's FP32 `linspace` evaluates them: the first
/// half ascending by the step, the second descending from the end.
fn linspace(end: usize, steps: usize) -> Vec<f32> {
    let index: Vec<f32> = (0..steps).map(|index| index as f32).collect();
    if steps == 1 {
        return index;
    }
    let end = end as f32;
    let step = end / (steps - 1) as f32;
    let halfway = (steps / 2) as f32;

    index
        .iter()
        .map(|&i| match i < halfway {
            true => i * step + 0.0,
            false => ((-i + (steps - 1) as f32) * -step + 0.0) + end,
        })
        .collect()
}

/// The table rows of the four corners each patch of a `height × width` grid samples, `[4,
/// patches]` corner-major, in merge order.
fn position_taps(side: usize, (height, width): (usize, usize), merge: usize) -> Vec<u32> {
    let floor =
        |size: usize| -> Vec<u32> { linspace(side - 1, size).iter().map(|v| *v as u32).collect() };
    let ceil = |floor: &[u32]| -> Vec<u32> {
        floor.iter().map(|v| (v + 1).min(side as u32 - 1)).collect()
    };
    let (top, left) = (floor(height), floor(width));
    let (bottom, right) = (ceil(&top), ceil(&left));

    let corner = |rows: &[u32], columns: &[u32]| -> Vec<u32> {
        let grid: Vec<u32> = rows
            .iter()
            .flat_map(|row| columns.iter().map(move |column| row * side as u32 + column))
            .collect();
        merge_order(&grid, (height, width), merge)
    };
    [
        corner(&top, &left),
        corner(&top, &right),
        corner(&bottom, &left),
        corner(&bottom, &right),
    ]
    .concat()
}

/// The bilinear weight of each of the four corners of each patch, `[4, patches]`, in merge
/// order.
fn position_weights(side: usize, (height, width): (usize, usize), merge: usize) -> Vec<f32> {
    let fraction = |size: usize| -> Vec<f32> {
        linspace(side - 1, size)
            .iter()
            .map(|v| v - (*v as u32) as f32)
            .collect()
    };
    let (down, across) = (fraction(height), fraction(width));
    let complement = |values: &[f32]| -> Vec<f32> { values.iter().map(|v| -v + 1.0).collect() };
    let (up, back) = (complement(&down), complement(&across));

    let corner = |vertical: &[f32], horizontal: &[f32]| -> Vec<f32> {
        let grid: Vec<f32> = vertical
            .iter()
            .flat_map(|v| horizontal.iter().map(move |h| v * h))
            .collect();
        merge_order(&grid, (height, width), merge)
    };
    [
        corner(&up, &back),
        corner(&up, &across),
        corner(&down, &back),
        corner(&down, &across),
    ]
    .concat()
}

/// A layer normalization with its bias.
struct LayerNorm {
    weight: Tensor,
    bias: Tensor,
    eps: f32,
}

impl LayerNorm {
    fn new(weights: &Weights<'_>, width: usize, eps: f32) -> Result<Self> {
        Ok(Self {
            weight: weights.at("weight").tensor(&[width], Parallel::None)?,
            bias: weights.at("bias").tensor(&[width], Parallel::None)?,
            eps,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        made(|out| {
            call::<LayerNormOp>(LayerNormArgs {
                x,
                weight: &self.weight,
                bias: &self.bias,
                eps: self.eps,
                out,
            })
        })
    }
}

/// Offsets and element lengths of the four 4-byte-aligned per-image host arrays packed into a
/// single `U32` buffer for one H2D transfer (`taps`, `weights`, `coordinates`, `offsets`).
struct GridMetadataLayout {
    frame: usize,
    patches: usize,
    taps: usize,
    weights: usize,
    coordinates: usize,
    offsets: usize,
}

/// Packs a grid's bilinear position taps (`u32`), bilinear weights (`f32` bits), 2D rotary
/// coordinates (`i32` bits), and per-frame attention offsets (`u32`) into one contiguous `Vec<u32>`
/// so `VisionTower::forward` stages all grid metadata in a single H2D transfer.
fn pack_grid_metadata(
    side: usize,
    merge: usize,
    [time, height, width]: [usize; 3],
) -> (Vec<u32>, GridMetadataLayout) {
    let frame = height * width;
    let patches = time * frame;
    let taps = position_taps(side, (height, width), merge);
    let weights = position_weights(side, (height, width), merge);
    let rows: Vec<i32> = (0..frame).map(|cell| (cell / width) as i32).collect();
    let columns: Vec<i32> = (0..frame).map(|cell| (cell % width) as i32).collect();
    let merged_rows = merge_order(&rows, (height, width), merge);
    let merged_columns = merge_order(&columns, (height, width), merge);
    let taps_len = taps.len();
    let weights_len = weights.len();
    let coords_len = 2 * patches;
    let offsets_len = time + 1;

    let mut packed = Vec::with_capacity(taps_len + weights_len + coords_len + offsets_len);
    packed.extend_from_slice(&taps);
    packed.extend(weights.into_iter().map(f32::to_bits));
    for axis in [&merged_rows, &merged_columns] {
        for _ in 0..time {
            packed.extend(axis.iter().map(|&coord| coord as u32));
        }
    }
    packed.extend((0..=time).map(|frame_idx| (frame_idx * frame) as u32));

    let layout = GridMetadataLayout {
        frame,
        patches,
        taps: taps_len,
        weights: weights_len,
        coordinates: coords_len,
        offsets: offsets_len,
    };
    (packed, layout)
}

/// Output projection of a vision sublayer: a single fused biased linear when unsharded, or a
/// row-parallel linear reduced over the tensor axis followed by a single bias addition under TP.
enum OutputLinear {
    Whole(Linear),
    Sharded { linear: RowLinear, bias: Tensor },
}

impl OutputLinear {
    fn new(
        weights: Weights<'_>,
        quantization: &Quantization,
        input: usize,
        output: usize,
        tensor: Split,
    ) -> Result<Self> {
        if tensor.parts <= 1 {
            return Ok(Self::Whole(Linear::biased(
                weights,
                quantization,
                input,
                output,
                Parallel::None,
            )?));
        }
        let bias = weights.at("bias").tensor(&[output], Parallel::None)?;
        let linear = RowLinear::new(weights, quantization, input, output, tensor)?;
        Ok(Self::Sharded { linear, bias })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        match self {
            Self::Whole(linear) => linear.forward(x),
            Self::Sharded { linear, bias } => linear.forward(x)?.reduce()?.broadcast_add(bias),
        }
    }
}

/// One block of the tower.
struct VisionBlock {
    norm1: LayerNorm,
    /// Fused `[Q | K | V]` projection (`[3 * local_hidden, hidden]`), quantized and column-sharded
    /// per head across the tensor axis when tensor parallelism is active.
    qkv: Linear,
    proj: OutputLinear,
    norm2: LayerNorm,
    fc1: Linear,
    fc2: OutputLinear,
}

/// A patch merger: four neighbouring patches' rows as one, projected into the language model's
/// width.
struct PatchMerger {
    norm: LayerNorm,
    fc1: Linear,
    fc2: OutputLinear,
    /// Whether the merged rows are normalized (the DeepStack mergers) rather than the patches.
    postshuffle: bool,
}

impl PatchMerger {
    fn forward(&self, hidden: &Tensor, width: usize) -> Result<Tensor> {
        let rows = hidden.len() * hidden.width() / width;
        let normalized = match self.postshuffle {
            true => self.norm.forward(&hidden.reshape(&[rows, width])?)?,
            false => self.norm.forward(hidden)?.reshape(&[rows, width])?,
        };
        let projected = self.fc1.forward(&normalized)?;
        // The mergers apply the exact GELU (`nn.GELU()`).
        let activated = projected.unary(Unary::GeluErf)?;
        self.fc2.forward(&activated)
    }
}

/// Image processor rules together with their pre-uploaded `[mean; std]` (`[2 * CHANNELS]` F32)
/// device normalization buffer.
struct BoundImages {
    rules: ImageRules,
    normalization: Tensor,
}

/// The Qwen3-VL vision tower.
pub struct VisionTower {
    patch_embed: Linear,
    pos_embed: Tensor,
    rotary: Rotary,
    blocks: Vec<VisionBlock>,
    merger: PatchMerger,
    deepstack_mergers: Vec<PatchMerger>,
    /// Attention heads held by this rank (`config.heads / tp.parts`).
    local_heads: usize,
    config: VisionConfig,
    /// The image processor an `encode` resizes, normalizes and patches a frame by; `None` for a
    /// tower whose checkpoint states none, which encodes no image.
    images: Option<BoundImages>,
}

impl VisionTower {
    /// The tower of `config` at `weights` (`model.visual`), its projections in the representation
    /// `quantization` states, optionally sharded across `tensor` when all sharded dimensions
    /// (`heads`, `intermediate`, and `hidden * merge²`) divide `tensor.parts`.
    ///
    /// Pass `Split::WHOLE` when `encode` runs outside a collective launch barrier (solo eager
    /// staging), or the rank's tensor split when the tower executes collectively across all TP
    /// ranks.
    ///
    /// # Errors
    ///
    /// A tensor the checkpoint does not hold.
    pub fn new(
        config: VisionConfig,
        weights: &Weights<'_>,
        quantization: &Quantization,
        tensor: Split,
    ) -> Result<Self> {
        let hidden = config.hidden;
        let merged_width = hidden * config.merge * config.merge;
        let parts = tensor.parts.max(1) as usize;
        let tp = if parts > 1
            && config.heads.is_multiple_of(parts)
            && config.intermediate.is_multiple_of(parts)
            && merged_width.is_multiple_of(parts)
        {
            tensor
        } else {
            Split::WHOLE
        };
        let tp_parts = tp.parts.max(1) as usize;
        let local_heads = config.heads / tp_parts;
        let column = match tp_parts {
            1 => Parallel::None,
            _ => Parallel::Column(tp),
        };
        let col_linear = |weights: Weights<'_>, input: usize, output: usize| {
            Linear::biased(weights, quantization, input, output, column)
        };
        let out_linear = |weights: Weights<'_>, input: usize, output: usize| {
            OutputLinear::new(weights, quantization, input, output, tp)
        };
        let merger = |weights: Weights<'_>, postshuffle: bool| -> Result<PatchMerger> {
            let norm_width = if postshuffle { merged_width } else { hidden };
            Ok(PatchMerger {
                norm: LayerNorm::new(&weights.at("norm"), norm_width, config.layer_norm_eps)?,
                fc1: col_linear(weights.at("linear_fc1"), merged_width, merged_width)?,
                fc2: out_linear(weights.at("linear_fc2"), merged_width, config.out_hidden)?,
                postshuffle,
            })
        };

        let blocks = (0..config.depth)
            .map(|index| {
                let block = weights.at("blocks").at(index);
                let qkv_mod = block.at("attn").at("qkv");
                let qkv = if tp_parts == 1 {
                    Linear::biased(qkv_mod, quantization, hidden, 3 * hidden, Parallel::None)?
                } else {
                    let q_rows = tp.range(hidden);
                    let local_hidden = q_rows.len();
                    let k_rows = hidden + q_rows.start..hidden + q_rows.end;
                    let v_rows = 2 * hidden + q_rows.start..2 * hidden + q_rows.end;
                    let runs = [q_rows, k_rows, v_rows];
                    let bias = qkv_mod
                        .at("bias")
                        .select(&[3 * local_hidden], &[(0, &runs)])?;
                    Linear::concat(quantization, hidden, &[(qkv_mod, &runs[..])])?.with_bias(bias)
                };
                Ok(VisionBlock {
                    norm1: LayerNorm::new(&block.at("norm1"), hidden, config.layer_norm_eps)?,
                    qkv,
                    proj: out_linear(block.at("attn").at("proj"), hidden, hidden)?,
                    norm2: LayerNorm::new(&block.at("norm2"), hidden, config.layer_norm_eps)?,
                    fc1: col_linear(
                        block.at("mlp").at("linear_fc1"),
                        hidden,
                        config.intermediate,
                    )?,
                    fc2: out_linear(
                        block.at("mlp").at("linear_fc2"),
                        config.intermediate,
                        hidden,
                    )?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let deepstack_mergers = (0..config.deepstack.len())
            .map(|index| merger(weights.at("deepstack_merger_list").at(index), true))
            .collect::<Result<Vec<_>>>()?;
        let head_dim = config.hidden / config.heads;

        let patch_proj = weights.at("patch_embed.proj");
        let patch_weight = patch_proj
            .at("weight")
            .tensor(
                &[
                    hidden,
                    config.in_channels,
                    config.temporal_patch_size,
                    config.patch_size,
                    config.patch_size,
                ],
                Parallel::None,
            )?
            .flatten_from(1)?;
        let patch_bias = patch_proj.at("bias").tensor(&[hidden], Parallel::None)?;

        Ok(Self {
            patch_embed: Linear::from_weight(patch_weight).with_bias(patch_bias),
            pos_embed: weights
                .at("pos_embed")
                .at("weight")
                .tensor(&[config.side * config.side, hidden], Parallel::None)?,
            rotary: Rotary::repeated(config.rope_theta, head_dim, 2)?,
            blocks,
            merger: merger(weights.at("merger"), false)?,
            deepstack_mergers,
            local_heads,
            config,
            images: None,
        })
    }

    /// The tower whose `encode` prepares a frame by `images`, the checkpoint's image processor
    /// (`ImageRules::open`), or by none when the checkpoint states no image processor.
    ///
    /// # Errors
    ///
    /// A processor that patches otherwise than the tower embeds: another patch size, temporal
    /// patch or merge, or a tower of other than three input channels.
    pub fn with_images(mut self, images: Option<ImageRules>) -> Result<Self> {
        self.images = match images {
            Some(rules) => {
                let processor = &rules.config;
                let tower = &self.config;
                let patched = [
                    processor.patch_size,
                    processor.temporal_patch_size,
                    processor.merge_size,
                ]
                .map(|extent| extent as usize);
                let embedded = [tower.patch_size, tower.temporal_patch_size, tower.merge];
                if patched != embedded || tower.in_channels != CHANNELS {
                    return Err(Error::new(format!(
                        "the image processor patches by {patched:?} (patch, temporal, merge), the \
                         tower embeds {embedded:?} of {} channels",
                        tower.in_channels
                    )));
                }
                let (mean, std) = rules.pixel_normalization();
                let packed = [mean[0], mean[1], mean[2], std[0], std[1], std[2]];
                let normalization =
                    Tensor::host(&packed, &[2 * CHANNELS])?.to_device(&self.pos_embed)?;
                Some(BoundImages {
                    rules,
                    normalization,
                })
            }
            None => None,
        };
        Ok(self)
    }

    /// The position embedding of a grid: the table's rows at the four corners each patch
    /// samples, weighed bilinearly in FP32, repeated over the grid's frames.
    fn position_embedding(
        &self,
        time: usize,
        frame: usize,
        taps: &Tensor,
        weights: &Tensor,
    ) -> Result<Tensor> {
        let hidden = self.config.hidden;
        let rows = self
            .pos_embed
            .take(taps, 0)?
            .reshape(&[4, frame, hidden])?
            .to_dtype(DType::F32)?;
        let blended = rows
            .broadcast_mul(weights)?
            .sum(0)?
            .to_dtype(self.pos_embed.dtype())?;
        let frames: Vec<&Tensor> = (0..time).map(|_| &blended).collect();
        concat(&frames, 0)
    }

    /// The features of one image of the patch grid `grid` from its `[patches, tubelet]` pixels:
    /// `[merged rows, width · (1 + deepstack)]`, the merged rows and then each DeepStack
    /// feature.
    ///
    /// # Errors
    ///
    /// Pixels that do not describe the grid.
    pub fn forward(&self, grid: [usize; 3], pixels: &Tensor) -> Result<Tensor> {
        let [time, height, width] = grid;
        let merge = self.config.merge;
        let hidden_width = self.config.hidden;
        let head_dim = hidden_width / self.config.heads;
        let local_heads = self.local_heads;
        let local_hidden = local_heads * head_dim;
        let patches = time * height * width;

        // Pack all four per-image host metadata arrays (`taps`, `weights`, `coordinates`,
        // `offsets`) into one contiguous `U32` H2D transfer, slicing typed zero-copy views on the
        // device.
        let (packed, layout) = pack_grid_metadata(self.config.side, merge, grid);
        let metadata = Tensor::host(&packed, &[packed.len()])?.to_device(pixels)?;
        let taps = metadata.narrow(0, 0, layout.taps)?;
        let pos_weights = metadata
            .narrow(0, layout.taps, layout.weights)?
            .view_as(DType::F32)?
            .reshape(&[4, layout.frame, 1])?;
        let coords_start = layout.taps + layout.weights;
        let coordinates = metadata
            .narrow(0, coords_start, layout.coordinates)?
            .view_as(DType::I32)?
            .reshape(&[2, layout.patches])?;
        let offsets = metadata.narrow(0, coords_start + layout.coordinates, layout.offsets)?;

        let embedded = self.patch_embed.forward(pixels)?;
        let mut hidden = embedded.broadcast_add(&self.position_embedding(
            time,
            layout.frame,
            &taps,
            &pos_weights,
        )?)?;
        drop((embedded, taps, pos_weights));

        let (cos, sin) = self.rotary.forward(&coordinates)?;
        drop((coordinates, metadata));

        let merged_width = hidden_width * merge * merge;
        let mut deepstack = Vec::new();
        for (index, block) in self.blocks.iter().enumerate() {
            let normalized = block.norm1.forward(&hidden)?;
            let qkv = block.qkv.forward(&normalized)?;
            drop(normalized);

            // Slice Q, K, V from the single fused QKV GEMM into contiguous `[patches, local_heads,
            // head_dim]` views (`ApplyRotaryEmb` expects dense rows and `DenseAttentionVarlen`
            // shares one `(kv_st, kv_sh)` stride pair across key and value).
            let slice_qkv = |offset: usize| -> Result<Tensor> {
                qkv.narrow(1, offset, local_hidden)?
                    .contiguous()?
                    .reshape(&[patches, local_heads, head_dim])
            };
            let turned = |x: Tensor| -> Result<Tensor> {
                made(|out| {
                    call::<ApplyRotaryEmb>(ApplyRotaryEmbArgs {
                        x: &x,
                        cos: &cos,
                        sin: &sin,
                        out,
                    })
                })
            };
            let (query, key, value) = (
                slice_qkv(0)?,
                slice_qkv(local_hidden)?,
                slice_qkv(2 * local_hidden)?,
            );
            drop(qkv);
            let (query, key) = (turned(query)?, turned(key)?);

            let attended = made(|out| {
                call::<DenseAttentionVarlen>(DenseAttentionVarlenArgs {
                    query: &query,
                    key: &key,
                    value: &value,
                    query_offsets: &offsets,
                    key_offsets: &offsets,
                    max_kv_len: patches,
                    max_seqlen_q: height * width,
                    scale: 1.0 / (head_dim as f32).sqrt(),
                    causal: 0,
                    out,
                })
            })?;
            drop((query, key, value));
            let attended = block
                .proj
                .forward(&attended.reshape(&[patches, local_hidden])?)?;
            hidden = hidden.broadcast_add(&attended)?;
            drop(attended);

            let projected = block.fc1.forward(&block.norm2.forward(&hidden)?)?;
            // The blocks' MLP applies the tanh approximation (`gelu_pytorch_tanh`).
            let activated = projected.unary(Unary::Gelu)?;
            drop(projected);
            hidden = hidden.broadcast_add(&block.fc2.forward(&activated)?)?;

            if let Some(slot) = self
                .config
                .deepstack
                .iter()
                .position(|block| *block == index)
            {
                deepstack.push(self.deepstack_mergers[slot].forward(&hidden, merged_width)?);
            }
        }

        let mut features = vec![self.merger.forward(&hidden, merged_width)?];
        features.extend(deepstack);
        concat(&features.iter().collect::<Vec<_>>(), 1)
    }
}

impl VisionTower {
    /// Encodes one image into the model's context keyed by content: writes its merged rows
    /// (`"features"`, `[rows, out_hidden]`) and their M-RoPE coordinates relative to the image's
    /// start (`"coordinates"`, `[rows, 3]` I32, [`block_coordinates`]).
    ///
    /// The context's past half is the frame the base decoded from the client's bytes, a host
    /// tensor `[height, width, 3]` of 8-bit RGB. On the device, the frame is resized to the grid
    /// the image processor sizes it to ([`ImageRules::grid`], `resize_bicubic`), normalized and
    /// cut into the tower's patch rows (`patchify`), and the tower runs over them.
    ///
    /// An empty past half is the profile run's, which names the kernels an encode launches: a
    /// black frame of the smallest grid the lent rows hold is encoded the same way.
    ///
    /// # Errors
    ///
    /// A call lent other than one request, a frame that is not `[height, width, 3]` U8, a tower
    /// whose checkpoint states no image processor, and an image whose grid the rules refuse.
    pub fn encode(&self, requests: &[Request], context: &mut Context) -> Result<()> {
        let [_] = requests else {
            return Err(Error::new(format!(
                "an encode of one image is lent {} requests",
                requests.len()
            )));
        };
        let mut fields = context.content_fields()?;
        let (frame, _) = context.split();
        let images = self.images.as_ref().ok_or_else(|| {
            Error::new("an encode of a checkpoint that states no image processor")
        })?;

        // The profile run's frame, held for the call.
        let black;
        let (grid, frame) = if frame.is_empty() {
            // The profile run's black frame, at the grid of the lent rows: one row of merge
            // blocks.
            let (merge, patch) = (self.config.merge, self.config.patch_size);
            let rows = fields.first().map_or(1, |(_, field)| field.len()).max(1);
            let grid = [1, merge, rows * merge];
            let (height, width) = (grid[1] * patch, grid[2] * patch);
            let pixels = vec![0_u8; height * width * CHANNELS];
            black = Tensor::host(&pixels, &[height, width, CHANNELS])?;
            (grid, &black)
        } else {
            let shape = frame.shape();
            let (&[height, width, CHANNELS], DType::U8) = (shape.as_slice(), frame.dtype()) else {
                return Err(Error::new(format!(
                    "an encode is lent a frame of {shape:?} {}, not [height, width, 3] U8",
                    frame.dtype().name()
                )));
            };
            let side = |side: usize| {
                u32::try_from(side).map_err(|_| Error::new("a frame side exceeds a u32"))
            };
            let grid = images.rules.grid(side(width)?, side(height)?)?;
            (
                [grid.t, grid.h, grid.w].map(|extent| extent as usize),
                frame,
            )
        };
        let pixels = self.pixels(images, frame, grid)?;

        let features = self.forward(grid, &pixels)?;
        drop(pixels);
        let merged = features
            .narrow(1, 0, self.config.out_hidden)?
            .contiguous()?;
        let rows = merged.len();
        let axes = block_coordinates(
            [grid[0] as u32, grid[1] as u32, grid[2] as u32],
            self.config.merge as u32,
        )
        .map_err(Error::new)?;
        // Each row's `[time, row, column]` together, as the field lays them out.
        let coords_row_major: Vec<i32> = axes[0]
            .iter()
            .zip(&axes[1])
            .zip(&axes[2])
            .flat_map(|((time, row), column)| [*time, *row, *column])
            .collect();
        let coords = Tensor::host(&coords_row_major, &[rows, 3])?.to_device(&merged)?;

        for (name, dst) in &mut fields {
            match name.as_str() {
                "features" => dst.slice_set(&merged, 0, 0)?,
                "coordinates" => dst.slice_set(&coords, 0, 0)?,
                _ => {}
            }
        }
        Ok(())
    }

    /// The patch rows `[patches, channels · temporal · patch²]` of `frame`, a host `[height,
    /// width, 3]` U8 frame, in the tower's element type: the frame moved to the device, resized
    /// to `grid`'s pixels with the antialiased bicubic filter of transformers' torchvision image
    /// processors, normalized by `rules` on the 0..=255 scale
    /// ([`ImageRules::pixel_normalization`]) and patched in merge order, each patch repeated over
    /// the temporal patch, as the processor's `pixel_values` lay them out.
    fn pixels(&self, images: &BoundImages, frame: &Tensor, grid: [usize; 3]) -> Result<Tensor> {
        self.frame_pixels(images, frame, grid, self.config.temporal_patch_size)
    }

    /// The patch rows of `frames`, `[height, width, 3]` U8 frames on the host or the device, of
    /// the patch grid `grid` (`[time, rows, columns]`), as the processor's `pixel_values` lay
    /// them out: one frame is an image, each patch repeated over the temporal patch
    /// (`VisionTower::pixels`); `time` times the temporal patch frames are a video, each
    /// temporal block's frames in order within its rows `[channels, temporal, patch, patch]`,
    /// the blocks one after another. Each frame is resized and normalized as an image's is, by
    /// the checkpoint's image processor ([`VisionTower::with_images`]).
    ///
    /// # Errors
    ///
    /// A tower whose checkpoint states no image processor, or a count of frames that is neither
    /// one image's nor the grid's ([`temporal_steps`]).
    pub fn patches(&self, frames: &[Tensor], grid: [usize; 3]) -> Result<Tensor> {
        let images = self
            .images
            .as_ref()
            .ok_or_else(|| Error::new("patches of a checkpoint that states no image processor"))?;
        let temporal = self.config.temporal_patch_size;
        if let ([frame], 1) = (frames, grid[0]) {
            return self.pixels(images, frame, grid);
        }
        let samples = temporal_steps(frames.len(), grid[0], temporal).ok_or_else(|| {
            Error::new(format!(
                "{} frames patched into the grid {grid:?} of temporal patch {temporal}",
                frames.len()
            ))
        })?;

        // Each frame's rows of one temporal step, set into its block's rows at its step.
        let patch = self.config.patch_size;
        let cells = grid[1] * grid[2];
        let dtype = self.pos_embed.dtype();
        let out = Tensor::temporary(
            &[grid[0] * cells, CHANNELS * temporal * patch * patch],
            dtype,
        );
        let steps = out.reshape(&[grid[0] * cells, CHANNELS, temporal, patch * patch])?;
        for (index, &sample) in samples.iter().enumerate() {
            let frame = &frames[sample];
            let (block, step) = (index / temporal, index % temporal);
            let rows = self
                .frame_pixels(images, frame, [1, grid[1], grid[2]], 1)?
                .reshape(&[cells, CHANNELS, 1, patch * patch])?;
            steps
                .narrow(0, block * cells, cells)?
                .narrow(2, step, 1)?
                .slice_set(&rows, 0, 0)?;
        }
        Ok(out)
    }

    /// The patch rows `[patches, channels · temporal · patch²]` of `frame` ([`Self::pixels`]),
    /// each patch repeated over `temporal` frames.
    fn frame_pixels(
        &self,
        images: &BoundImages,
        frame: &Tensor,
        grid: [usize; 3],
        temporal: usize,
    ) -> Result<Tensor> {
        let patch = self.config.patch_size;
        let (rows, columns) = (grid[1] * patch, grid[2] * patch);
        let tubelet = CHANNELS * temporal * patch * patch;

        // The frame's channels first: a view of its interleaved bytes on the device.
        let planes = frame.to_device(&self.pos_embed)?.permute(&[2, 0, 1])?;
        let mut resized = Tensor::temporary(&[CHANNELS, rows, columns], DType::U8);
        call::<ResizeBicubic>(ResizeBicubicArgs {
            x: &planes,
            out: &mut resized,
        })?;
        drop(planes);

        let mean = images.normalization.narrow(0, 0, CHANNELS)?;
        let std = images.normalization.narrow(0, CHANNELS, CHANNELS)?;
        let dtype = self.pos_embed.dtype();
        let mut pixels = Tensor::temporary(&[grid[1] * grid[2], tubelet], dtype);
        call::<Patchify>(PatchifyArgs {
            x: &resized,
            mean: &mean,
            std: &std,
            patch,
            merge: self.config.merge,
            temporal,
            out: &mut pixels,
        })?;
        Ok(pixels)
    }
}

/// Places cached vision rows into `embedded` (`[tokens, hidden]`) and computes the `[3, tokens]`
/// M-RoPE coordinates from `positions` (`[tokens]` I32) using the lent content context fields
/// (`"features"`, `"coordinates"`) and mask (`context.split().1`).
///
/// On steps lent no content context (decode/verify), returns `embedded` and `positions` unchanged.
pub fn place(
    embedded: Tensor,
    positions: &Tensor,
    context: &mut Context,
) -> Result<(Tensor, Tensor)> {
    let fields = context.content_fields()?;
    let (_, marks) = context.split();
    if fields.is_empty() || !marks.is_bound() {
        let passthrough = positions.narrow(0, 0, positions.len())?;
        return Ok((embedded, passthrough));
    }
    let features = fields
        .iter()
        .find(|(name, _)| name == "features")
        .map(|(_, tensor)| tensor)
        .ok_or_else(|| Error::new("content context missing `features` field"))?;
    let coordinates = fields
        .iter()
        .find(|(name, _)| name == "coordinates")
        .map(|(_, tensor)| tensor)
        .ok_or_else(|| Error::new("content context missing `coordinates` field"))?;

    let hidden = marks.where_cond(features, &embedded)?;
    let tokens = positions.len();
    let text = positions
        .reshape(&[1, tokens])?
        .broadcast_as(&[3, tokens])?;
    let image = coordinates.transpose(0, 1)?.broadcast_add(&text)?;
    let mask = marks.transpose(0, 1)?.broadcast_as(&[3, tokens])?;
    let rope_positions = mask.where_cond(&image, &text)?;
    Ok((hidden, rope_positions))
}

/// The sample each temporal step of a video's patch grid reads: `samples` sampled frames fill
/// `time` temporal blocks of `temporal` frames each, the last block padded with the last sample
/// as Qwen3-VL's video processor pads the samples to a multiple of its temporal patch. `None`
/// for a count of samples that does not fill exactly `time` blocks.
pub fn temporal_steps(samples: usize, time: usize, temporal: usize) -> Option<Vec<usize>> {
    if samples == 0 || temporal == 0 || samples.div_ceil(temporal) != time {
        return None;
    }
    Some(
        (0..time * temporal)
            .map(|step| step.min(samples - 1))
            .collect(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A tower merging 2 x 2 patches, image placeholder 1 and video placeholder 2.
    fn config() -> VisionConfig {
        VisionConfig {
            depth: 1,
            hidden: 16,
            intermediate: 64,
            heads: 1,
            merge: 2,
            side: 4,
            in_channels: 3,
            temporal_patch_size: 2,
            patch_size: 16,
            layer_norm_eps: DEFAULT_LAYER_NORM_EPS,
            rope_theta: DEFAULT_ROPE_THETA,
            deepstack: Vec::new(),
            out_hidden: 16,
            image_token: 1,
            video_token: 2,
        }
    }

    /// A video of two time steps is two runs behind timestamps of their own, each one step of
    /// its grid at the clock, which every step advances by its wider merged side; an image
    /// beside it takes its grid whole (`get_rope_index` of transformers' Qwen3-VL).
    #[test]
    fn a_videos_time_steps_are_runs_of_their_own() {
        let ids = [5, 2, 2, 2, 2, 6, 2, 2, 2, 2, 7, 1, 1];
        let coordinates = rope_index(&ids, &[[2, 4, 4], [1, 2, 4]], &config()).unwrap();

        let time = [0, 1, 1, 1, 1, 3, 4, 4, 4, 4, 6, 7, 7];
        let rows = [0, 1, 1, 2, 2, 3, 4, 4, 5, 5, 6, 7, 7];
        let columns = [0, 1, 2, 1, 2, 3, 4, 5, 4, 5, 6, 7, 8];
        assert_eq!(coordinates, [time, rows, columns].concat());

        // A step short of its grid's tokens, or a grid of no run, is refused.
        assert!(rope_index(&ids[..9], &[[2, 4, 4], [1, 2, 4]], &config()).is_err());
        assert!(rope_index(&ids[..10], &[[2, 4, 4], [1, 2, 4]], &config()).is_err());
    }

    /// A video's samples fill its grid's temporal blocks in order, the last block padded with
    /// the last sample; a count that fills more or fewer blocks than the grid's is refused.
    #[test]
    fn a_videos_last_temporal_block_repeats_its_last_sample() {
        assert_eq!(temporal_steps(6, 3, 2), Some(vec![0, 1, 2, 3, 4, 5]));
        assert_eq!(temporal_steps(5, 3, 2), Some(vec![0, 1, 2, 3, 4, 4]));
        assert_eq!(temporal_steps(4, 3, 2), None);
        assert_eq!(temporal_steps(7, 3, 2), None);
        assert_eq!(temporal_steps(0, 0, 2), None);
    }

    #[test]
    fn vision_config_requires_positive_perfect_square_position_embeddings() {
        let make = |positions: usize| {
            serde_json::json!({
                "vision_config": {
                    "depth": 27,
                    "hidden_size": 1152,
                    "num_heads": 16,
                    "spatial_merge_size": 2,
                    "num_position_embeddings": positions,
                    "out_hidden_size": 2048
                },
                "image_token_id": 151655,
                "video_token_id": 151656
            })
            .to_string()
            .into_bytes()
        };

        let valid = VisionConfig::from_json(&make(2304), "config.json").unwrap();
        assert_eq!(valid.side, 48);
        assert_eq!(valid.layer_norm_eps, DEFAULT_LAYER_NORM_EPS);
        assert_eq!(valid.rope_theta, DEFAULT_ROPE_THETA);

        let custom = serde_json::json!({
            "vision_config": {
                "depth": 27,
                "hidden_size": 1152,
                "num_heads": 16,
                "spatial_merge_size": 2,
                "num_position_embeddings": 2304,
                "out_hidden_size": 2048,
                "layer_norm_eps": 1e-5,
                "rope_theta": 50_000.0
            },
            "image_token_id": 151655,
            "video_token_id": 151656
        })
        .to_string()
        .into_bytes();
        let parsed_custom = VisionConfig::from_json(&custom, "config.json").unwrap();
        assert_eq!(parsed_custom.layer_norm_eps, 1e-5);
        assert_eq!(parsed_custom.rope_theta, 50_000.0);

        for invalid in [0, 15, 17, 2305] {
            let err = VisionConfig::from_json(&make(invalid), "config.json").unwrap_err();
            assert!(
                err.to_string().contains("num_position_embeddings"),
                "positions={invalid}: {err}"
            );
        }
    }

    #[test]
    fn grid_metadata_packs_taps_weights_coordinates_and_offsets_bit_exactly() {
        let grid = [2, 4, 6];
        let (side, merge) = (48, 2);
        let (packed, layout) = pack_grid_metadata(side, merge, grid);

        assert_eq!(layout.frame, 24);
        assert_eq!(layout.patches, 48);
        assert_eq!(
            packed.len(),
            layout.taps + layout.weights + layout.coordinates + layout.offsets
        );

        let expected_taps = position_taps(side, (4, 6), merge);
        let expected_weights = position_weights(side, (4, 6), merge);
        assert_eq!(&packed[..layout.taps], expected_taps.as_slice());

        let weights_end = layout.taps + layout.weights;
        let unpacked_weights: Vec<f32> = packed[layout.taps..weights_end]
            .iter()
            .map(|&bits| f32::from_bits(bits))
            .collect();
        assert_eq!(unpacked_weights, expected_weights);

        let coords_end = weights_end + layout.coordinates;
        let unpacked_coords: Vec<i32> = packed[weights_end..coords_end]
            .iter()
            .map(|&bits| bits as i32)
            .collect();
        assert_eq!(unpacked_coords.len(), 2 * 48);
        // Each temporal frame repeats the same merge-ordered spatial coordinates.
        assert_eq!(&unpacked_coords[0..24], &unpacked_coords[24..48]);
        assert_eq!(&unpacked_coords[48..72], &unpacked_coords[72..96]);
        assert_eq!(&packed[coords_end..], &[0, 24, 48]);
    }
}

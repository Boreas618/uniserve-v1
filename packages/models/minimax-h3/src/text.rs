//! The text encoder: Qwen3-VL's language model over the prompt, its first layers' output the
//! features the denoiser's refiner reads (the reference keeps the stream after layer 50 and
//! applies no final norm).
//!
//! ```text
//! hidden            = embed_tokens(ids)
//! layer i:  x, res  = input_layernorm(hidden, res)        the first layer normalizes alone
//!           hidden  = self_attn(x)       causal over the prompt; q/k RMS norms fused into
//!                                        interleaved M-RoPE over (time, height, width)
//!           x, res  = post_attention_layernorm(hidden, res)
//!           hidden  = mlp(x)             down(silu(gate(x)) · up(x))
//! features          = hidden + res
//! ```
//!
//! A text prompt's coordinates are its token index on every axis. A prompt that presents images
//! holds a run of placeholders for each, which the vision tower's merged rows replace before the
//! first layer, its DeepStack features added to the first layers' outputs.

use layers::nn::{Embedding, Heads, Linear, Mlp, Partial, RmsNorm, Rotary, RowLinear, kv_split};
use layers::ops::{DenseAttentionVarlen, DenseAttentionVarlenArgs, QkNormRope, QkNormRopeArgs};
use layers::prelude::*;
use layers::quantization::Quantization;
use layers::vision::{ImageRules, VisionConfig, VisionTower, rope_index, vision_rows};
use serde::Deserialize;
use serde_json::Value;

/// The layers whose output the denoiser reads.
const RETAINED_LAYERS: usize = 50;

/// What the text encoder reads of `text_encoder/config.json`'s `text_config`.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct TextConfig {
    hidden_size: usize,
    intermediate_size: usize,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    eps: f32,
    rope_theta: f32,
    mrope_section: Vec<usize>,
    max_position_embeddings: usize,
    vocab_size: usize,
    num_hidden_layers: usize,
}

/// The fields of the text encoder's configuration, `text_encoder/config.json`: Hugging Face's
/// Qwen3-VL language model, stated at the top level or under `text_config`.
#[derive(Deserialize)]
struct TextFile {
    hidden_size: usize,
    intermediate_size: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    rms_norm_eps: f32,
    rope_theta: Option<f32>,
    /// The rotary parameters, under `rope_scaling` or, as Transformers 5 names them,
    /// `rope_parameters`.
    rope_scaling: Option<RopeFile>,
    rope_parameters: Option<RopeFile>,
    max_position_embeddings: usize,
    vocab_size: usize,
    num_hidden_layers: usize,
}

/// The rotary parameters of [`TextFile`].
#[derive(Deserialize)]
struct RopeFile {
    mrope_section: Vec<usize>,
    rope_theta: Option<f32>,
}

impl TextConfig {
    pub(crate) fn read(checkpoint: &Checkpoint) -> Result<Self> {
        let file = "text_encoder/config.json";
        Self::parse_json(&checkpoint.file(file)?, file)
    }

    pub(crate) fn parse_json(bytes: &[u8], file: &str) -> Result<Self> {
        let mut stated: Value = serde_json::from_slice(bytes)?;
        let text: TextFile = match stated.get_mut("text_config") {
            Some(nested) => serde_json::from_value(nested.take()),
            None => serde_json::from_value(stated),
        }
        .map_err(|error| Error::new(format!("{file}: {error}")))?;
        let rope = text
            .rope_scaling
            .or(text.rope_parameters)
            .ok_or_else(|| Error::new(format!("{file} states no mrope_section")))?;
        let rope_theta = text
            .rope_theta
            .or(rope.rope_theta)
            .ok_or_else(|| Error::new(format!("{file} states no rope_theta")))?;

        let config = Self {
            hidden_size: text.hidden_size,
            intermediate_size: text.intermediate_size,
            heads: text.num_attention_heads,
            kv_heads: text.num_key_value_heads,
            head_dim: text.head_dim,
            eps: text.rms_norm_eps,
            rope_theta,
            mrope_section: rope.mrope_section,
            max_position_embeddings: text.max_position_embeddings,
            vocab_size: text.vocab_size,
            num_hidden_layers: text.num_hidden_layers,
        };
        config.validate(file)?;
        Ok(config)
    }

    fn validate(&self, file: &str) -> Result<()> {
        for (name, value) in [
            ("hidden_size", self.hidden_size),
            ("intermediate_size", self.intermediate_size),
            ("num_attention_heads", self.heads),
            ("num_key_value_heads", self.kv_heads),
            ("head_dim", self.head_dim),
            ("max_position_embeddings", self.max_position_embeddings),
            ("vocab_size", self.vocab_size),
        ] {
            if value == 0 {
                return Err(Error::new(format!("{file}: {name} must be positive")));
            }
        }
        if !self.heads.is_multiple_of(self.kv_heads) {
            return Err(Error::new(format!(
                "{file}: num_attention_heads ({}) must be a multiple of num_key_value_heads ({})",
                self.heads, self.kv_heads
            )));
        }
        if self.num_hidden_layers < RETAINED_LAYERS {
            return Err(Error::new(format!(
                "{file} states {} layers, fewer than the {RETAINED_LAYERS} layers MiniMax-H3's \
                 denoiser conditions on",
                self.num_hidden_layers
            )));
        }
        if !self.eps.is_finite() || self.eps <= 0.0 {
            return Err(Error::new(format!(
                "{file}: rms_norm_eps ({}) must be finite and positive",
                self.eps
            )));
        }
        if !self.rope_theta.is_finite() || self.rope_theta <= 0.0 {
            return Err(Error::new(format!(
                "{file}: rope_theta ({}) must be finite and positive",
                self.rope_theta
            )));
        }
        let mrope_total: usize = self.mrope_section.iter().sum();
        if self.mrope_section.is_empty() || 2 * mrope_total != self.head_dim {
            return Err(Error::new(format!(
                "{file}: 2 * sum(mrope_section) ({}) must equal head_dim ({})",
                2 * mrope_total,
                self.head_dim
            )));
        }
        Ok(())
    }
}

/// One decoder layer's causal attention.
struct SelfAttention {
    query: Linear,
    key: Linear,
    value: Linear,
    output: RowLinear,
    query_norm: RmsNorm,
    key_norm: RmsNorm,
}

/// One decoder layer.
struct Layer {
    input_layernorm: RmsNorm,
    self_attn: SelfAttention,
    post_attention_layernorm: RmsNorm,
    mlp: Mlp,
}

/// The text encoder's language model, its retained layers, tensor parallel over the text
/// encoder's block (Megatron's split: each rank holds its block of the query and key/value
/// heads and of the MLP's gated width, the output and down projections sum their partial
/// products over the block's tensor axis, and the embedding table is split by vocabulary rows).
/// The vision tower is likewise tensor-parallel over `tensor` whenever its head and MLP widths
/// divide the split, producing identical reduced merged rows on every rank.
pub(crate) struct TextEncoder {
    visual: VisionTower,
    vision: VisionConfig,
    embed_tokens: Embedding,
    rotary: Rotary,
    layers: Vec<Layer>,
    /// The query and key/value heads this rank attends.
    heads: (usize, usize),
    config: TextConfig,
}

impl TextEncoder {
    /// The encoder at `weights` (the text encoder's directory), as rank `tensor.index` of the
    /// text encoder's tensor split holds it.
    pub(crate) fn new(
        (config, vision, images): (TextConfig, VisionConfig, ImageRules),
        weights: &Weights<'_>,
        tensor: Split,
        quantization: &Quantization,
    ) -> Result<Self> {
        let model = weights.at("model").at("language_model");
        let eps = config.eps;
        // Each rank projects its block of the query heads and the key/value heads they read:
        // a block of them, or the one head it shares with consecutive ranks when the split
        // outnumbers them (`kv_split`).
        let heads = Heads {
            heads: config.heads,
            kv_heads: config.kv_heads,
            head_dim: config.head_dim,
            max_kv_len: config.max_position_embeddings,
        };
        let kv = kv_split(tensor, heads.heads, heads.kv_heads)
            .map_err(|error| Error::new(format!("the text encoder's attention: {error}")))?;
        let local = heads.split(tensor)?;
        let column = |split: Split| match split.parts {
            1 => Parallel::None,
            _ => Parallel::Column(split),
        };
        let columns = column(tensor);

        let hidden = config.hidden_size;
        let query_width = config.heads * config.head_dim;
        let kv_width = config.kv_heads * config.head_dim;
        if config.num_hidden_layers < RETAINED_LAYERS {
            return Err(Error::new(format!(
                "text_encoder/config.json states {} layers, fewer than the {RETAINED_LAYERS} \
                 layers MiniMax-H3's denoiser conditions on",
                config.num_hidden_layers
            )));
        }
        let layers = (0..RETAINED_LAYERS)
            .map(|index| {
                let layer = model.at("layers").at(index);
                let attention = layer.at("self_attn");

                Ok(Layer {
                    input_layernorm: RmsNorm::new(layer.at("input_layernorm"), hidden, eps)?,
                    self_attn: SelfAttention {
                        query: Linear::new(
                            attention.at("q_proj"),
                            quantization,
                            hidden,
                            query_width,
                            columns,
                        )?,
                        key: Linear::new(
                            attention.at("k_proj"),
                            quantization,
                            hidden,
                            kv_width,
                            column(kv),
                        )?,
                        value: Linear::new(
                            attention.at("v_proj"),
                            quantization,
                            hidden,
                            kv_width,
                            column(kv),
                        )?,
                        output: RowLinear::new(
                            attention.at("o_proj"),
                            quantization,
                            query_width,
                            hidden,
                            tensor,
                        )?,
                        query_norm: RmsNorm::new(attention.at("q_norm"), config.head_dim, eps)?,
                        key_norm: RmsNorm::new(attention.at("k_norm"), config.head_dim, eps)?,
                    },
                    post_attention_layernorm: RmsNorm::new(
                        layer.at("post_attention_layernorm"),
                        hidden,
                        eps,
                    )?,
                    mlp: Mlp::new(
                        layer.at("mlp"),
                        quantization,
                        hidden,
                        config.intermediate_size,
                        columns,
                    )?,
                })
            })
            .collect::<Result<Vec<_>>>()?;

        Ok(Self {
            visual: VisionTower::new(
                vision.clone(),
                &weights.at("model").at("visual"),
                quantization,
                tensor,
            )?
            .with_images(Some(images))?,
            vision,
            embed_tokens: Embedding::vocab_parallel(
                model.at("embed_tokens"),
                config.vocab_size,
                hidden,
                tensor,
            )?,
            rotary: Rotary::interleaved(config.rope_theta, config.head_dim, &config.mrope_section)?,
            layers,
            heads: (local.heads, local.kv_heads),
            config,
        })
    }

    /// The patch rows of a condition the prompt presents, of the patch grid `grid`, from its
    /// `frames` (`[height, width, 3]` U8 on the device): one frame of an image, or the sampled
    /// frames of a video, resized and normalized by the conditioner's image processor
    /// ([`VisionTower::patches`]).
    pub(crate) fn vision_patches(&self, frames: &[Tensor], grid: [usize; 3]) -> Result<Tensor> {
        self.visual.patches(frames, grid)
    }

    /// The causal attention of `layer` over `x`, the prompt's `[tokens, hidden]` rows.
    fn attend(
        &self,
        attention: &SelfAttention,
        x: &Tensor,
        (cos, sin): (&Tensor, &Tensor),
        offsets: &Tensor,
    ) -> Result<Partial> {
        let head_dim = self.config.head_dim;
        let (heads, kv_heads) = self.heads;
        let tokens = x.len();

        let mut query = attention
            .query
            .forward(x)?
            .reshape(&[tokens, heads, head_dim])?;
        let mut key = attention
            .key
            .forward(x)?
            .reshape(&[tokens, kv_heads, head_dim])?;
        let value = attention
            .value
            .forward(x)?
            .reshape(&[tokens, kv_heads, head_dim])?;

        call::<QkNormRope>(QkNormRopeArgs {
            query: Some(&mut query),
            key: &mut key,
            query_weight: attention.query_norm.weight(),
            key_weight: attention.key_norm.weight(),
            cos,
            sin,
            eps: attention.query_norm.eps(),
            centred: attention.query_norm.is_centred(),
            interleaved: false,
        })?;
        let mut attended = Tensor::unbound();
        call::<DenseAttentionVarlen>(DenseAttentionVarlenArgs {
            query: &query,
            key: &key,
            value: &value,
            query_offsets: offsets,
            key_offsets: offsets,
            max_kv_len: self.config.max_position_embeddings,
            max_seqlen_q: 0,
            scale: 1.0 / (head_dim as f32).sqrt(),
            causal: 1,
            out: &mut attended,
        })?;
        drop((query, key, value));

        attention
            .output
            .forward(&attended.reshape(&[tokens, heads * head_dim])?)
    }

    /// Encodes the prompt `ids` (`[tokens]` U32 on the device; `prompt` the same ids on the
    /// host) into the first rows of `out`, `[capacity, hidden]`, and leaves its other rows as
    /// they are. `images` holds the pixels of the images the prompt presents, their `[patches,
    /// tubelet]` rows one image after another, each of the patch grid of `grids`.
    ///
    /// The encoder computes at the capacity, every request of a capacity at the same extents (the
    /// extents the deployment's kernels were prepared at): the prompt is followed by padding ids
    /// in one causal sequence, so no prompt row reads a padding row, and the padding rows are not
    /// written.
    pub(crate) fn encode(
        &self,
        (prompt, ids): (&[u32], &Tensor),
        (grids, images): (&[[usize; 3]], &Tensor),
        out: &mut Tensor,
    ) -> Result<()> {
        let (tokens, capacity) = (ids.len(), out.len());
        let width = out.width();
        if tokens == 0 || tokens > capacity || prompt.len() != tokens {
            return Err(Error::new(format!(
                "a prompt of {tokens} ids ({} on the host) encoded into {capacity} rows",
                prompt.len()
            )));
        }
        let rows = u32::try_from(capacity)
            .map_err(|_| Error::new(format!("a capacity of {capacity} rows")))?;

        // The padding ids are zeros, one sequence of the capacity's rows.
        let mut padded = ids.zeros_on(&[capacity], ids.dtype())?;
        padded.slice_set(ids, 0, 0)?;
        let offsets = ids.constant(&[0_u32, rows], &[2])?;

        // Each axis of the prompt's coordinates (`[3, tokens]`), then the padding's, continuing
        // past the furthest coordinate as text does.
        let coordinates = rope_index(prompt, grids, &self.vision)?;
        let next = coordinates.iter().max().map_or(0, |furthest| furthest + 1);
        let padding = (capacity - tokens) as i32;
        let coordinates: Vec<i32> = coordinates
            .chunks_exact(tokens)
            .flat_map(|axis| axis.iter().copied().chain(next..next + padding))
            .collect();
        let positions = Tensor::host(&coordinates, &[3, capacity])?.to_device(ids)?;
        let (cos, sin) = self.rotary.forward(&positions)?;
        let (ids, offsets) = (&padded, &offsets);

        let mut hidden = self.embed_tokens.forward(ids)?;

        // Each image's features, its merged rows set in place of its placeholders.
        let mut vision: Option<(Tensor, Tensor)> = None;
        if !grids.is_empty() {
            let mut features = Vec::with_capacity(grids.len());
            let mut first = 0;
            for grid in grids {
                let patches = grid.iter().product::<usize>();
                let pixels = images.narrow(0, first, patches)?;
                features.push(self.visual.forward(*grid, &pixels)?);
                first += patches;
            }
            let features = concat(&features.iter().collect::<Vec<_>>(), 0)?;
            let merged = features.len();

            let rows = vision_rows(prompt, &self.vision);
            if rows.len() != merged {
                return Err(Error::new(format!(
                    "the images merge to {merged} rows and the prompt holds {} placeholders",
                    rows.len()
                )));
            }
            let rows = Tensor::host(&rows, &[merged])?.to_device(ids)?;
            let index = rows
                .reshape(&[merged, 1])?
                .broadcast_as(&[merged, width])?
                .contiguous()?;
            hidden = hidden.scatter(&index, &features.narrow(1, 0, width)?.contiguous()?, 0)?;
            vision = Some((rows, features));
        }

        let deepstack = self.vision.deepstack();
        let mut residual: Option<Tensor> = None;
        for (index, layer) in self.layers.iter().enumerate() {
            let normalized = match residual.as_mut() {
                None => {
                    let normalized = layer.input_layernorm.forward(&hidden)?;
                    residual = Some(hidden);
                    normalized
                }
                Some(stream) => layer.input_layernorm.add(Partial::from(hidden), stream)?,
            };
            let stream = residual
                .as_mut()
                .ok_or_else(|| Error::new("the residual stream opens at the first layer"))?;

            let mixed = self.attend(&layer.self_attn, &normalized, (&cos, &sin), offsets)?;
            drop(normalized);
            let normalized = layer.post_attention_layernorm.add(mixed, stream)?;
            // The DeepStack features add into the whole output.
            hidden = layer.mlp.forward(&normalized)?.reduce()?;

            // The first layers' outputs take the images' DeepStack features at their rows.
            if let Some((rows, features)) = vision.as_ref().filter(|_| index < deepstack) {
                let feature = features
                    .narrow(1, (index + 1) * width, width)?
                    .contiguous()?;
                hidden = hidden.index_add(rows, &feature, 0)?;
            }
        }

        let residual = residual.ok_or_else(|| Error::new("a decoder stack of no layers"))?;
        let encoded = hidden.broadcast_add(&residual)?;
        out.slice_set(&encoded.narrow(0, 0, tokens)?, 0, 0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn valid_text_config() -> TextConfig {
        TextConfig {
            hidden_size: 5120,
            intermediate_size: 25600,
            heads: 64,
            kv_heads: 8,
            head_dim: 128,
            eps: 1e-6,
            rope_theta: 5_000_000.0,
            mrope_section: vec![24, 20, 20],
            max_position_embeddings: 262_144,
            vocab_size: 151_936,
            num_hidden_layers: 64,
        }
    }

    #[test]
    fn text_config_validates_bounds_and_retained_layers() {
        let base = valid_text_config();
        assert!(base.validate("text_encoder/config.json").is_ok());

        let mut too_few = base.clone();
        too_few.num_hidden_layers = RETAINED_LAYERS - 1;
        assert!(too_few.validate("text_encoder/config.json").is_err());

        let mut bad_mrope = base.clone();
        bad_mrope.mrope_section = vec![24, 20, 10];
        assert!(bad_mrope.validate("text_encoder/config.json").is_err());

        let mut bad_gqa = base.clone();
        bad_gqa.kv_heads = 7;
        assert!(bad_gqa.validate("text_encoder/config.json").is_err());

        let mut bad_eps = base.clone();
        bad_eps.eps = 0.0;
        assert!(bad_eps.validate("text_encoder/config.json").is_err());
    }
}

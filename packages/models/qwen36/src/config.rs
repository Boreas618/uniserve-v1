//! The fields of `config.json` the model reads.

use std::ops::Range;

use layers::nn::{GatedDeltaConfig, Rotary, kv_split};
use layers::quantization::Quantization;
use layers::ops::axes;
use serde::Deserialize;
use evoserve::context::Slice;
use evoserve::mesh::{DeviceMesh, Split};
use evoserve::prelude::{DType, Error, Result};

/// A Qwen3.6 checkpoint's configuration: Hugging Face's `Qwen3_5MoeConfig`, whose language
/// model's fields are under `text_config`.
#[derive(Clone, Debug, Deserialize)]
pub struct Config {
    pub text_config: TextConfig,
    /// How the checkpoint stores its projections (`quantization_config`), normalized as read.
    #[serde(default, rename = "quantization_config")]
    pub quantization: Quantization,
}

/// What a layer mixes its tokens with (`layer_types`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LayerType {
    /// A gated delta network over the request's overwritten state.
    LinearAttention,
    /// Gated attention over the request's appended keys and values.
    FullAttention,
}

/// The rotary embedding's parameters (`rope_parameters`).
#[derive(Clone, Debug, Deserialize)]
pub struct RopeParameters {
    pub rope_theta: f32,
    /// The share of a head's channels the embedding rotates.
    #[serde(default = "whole")]
    pub partial_rotary_factor: f32,
    /// The frequencies of the rotated channels each M-RoPE axis (time, row, column) turns by,
    /// dealt to the axes in turn (`mrope_interleaved`): the rotation of an image's rows.
    #[serde(default)]
    pub mrope_section: Vec<usize>,
}

fn whole() -> f32 {
    1.0
}

/// The language model's configuration, Hugging Face's `Qwen3_5MoeTextConfig`.
#[derive(Clone, Debug, Deserialize)]
pub struct TextConfig {
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub layer_types: Vec<LayerType>,
    pub vocab_size: usize,
    pub max_position_embeddings: usize,
    pub rms_norm_eps: f32,
    #[serde(default)]
    pub tie_word_embeddings: bool,

    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    /// Whether each attention head's output is gated by a sigmoid of a projection beside its
    /// query.
    #[serde(default = "gated")]
    pub attn_output_gate: bool,
    pub rope_parameters: RopeParameters,

    pub linear_num_key_heads: usize,
    pub linear_num_value_heads: usize,
    pub linear_key_head_dim: usize,
    pub linear_value_head_dim: usize,
    pub linear_conv_kernel_dim: usize,

    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub moe_intermediate_size: usize,
    pub shared_expert_intermediate_size: usize,

    /// The multi-token-prediction layers the checkpoint carries: its drafter.
    #[serde(default)]
    pub mtp_num_hidden_layers: usize,
    #[serde(default, alias = "dtype")]
    pub torch_dtype: Option<String>,
    /// The element type the checkpoint keeps its gated delta rules' state matrices in
    /// (`mamba_ssm_dtype`, `float32` in the released checkpoints); `None` where it states none.
    #[serde(default, deserialize_with = "layers::nn::state_dtype")]
    pub mamba_ssm_dtype: Option<DType>,
}

fn gated() -> bool {
    true
}

impl TextConfig {
    /// Checks that the declared layer types match `num_hidden_layers`.
    pub fn validate(&self) -> Result<()> {
        if self.layer_types.len() != self.num_hidden_layers {
            return Err(Error::new(format!(
                "{} layer types for {} layers",
                self.layer_types.len(),
                self.num_hidden_layers
            )));
        }
        Ok(())
    }

    /// Whether decoder layer `layer` uses full attention.
    pub fn is_full_attention(&self, layer: usize) -> bool {
        self.layer_types[layer] == LayerType::FullAttention
    }

    /// Each held decoder layer's `(index, kind, ordinal)`, where `ordinal` counts earlier layers
    /// of the same kind within `held`.
    pub fn layer_kinds(&self, held: Range<usize>) -> Vec<(usize, LayerType, usize)> {
        let mut ordinals = [0usize; 2];
        self.layer_types[held.clone()]
            .iter()
            .zip(held)
            .map(|(&kind, index)| {
                let ordinal = ordinals[kind as usize];
                ordinals[kind as usize] += 1;
                (index, kind, ordinal)
            })
            .collect()
    }

    /// The channels of a head the rotary embedding turns.
    pub fn rotary_dim(&self) -> usize {
        (self.head_dim as f32 * self.rope_parameters.partial_rotary_factor) as usize
    }

    /// The default and interleaved M-RoPE rotary tables for this configuration.
    pub fn rotaries(&self) -> Result<(Rotary, Rotary)> {
        let rope = &self.rope_parameters;
        let dim = self.rotary_dim();
        Ok((
            Rotary::new(rope.rope_theta, dim)?,
            Rotary::interleaved(rope.rope_theta, dim, &rope.mrope_section)?,
        ))
    }

    /// The decoder layers of `kind` among `layers`.
    pub fn layers_of(&self, layers: Range<usize>, kind: LayerType) -> usize {
        self.layer_types[layers]
            .iter()
            .filter(|layer| **layer == kind)
            .count()
    }

    /// The gated delta networks' shape and numerics over activations of `activations`: SiLU-gated
    /// output norms, each value head's matrix stored `[key_dim, value_dim]` for coalesced chunked
    /// prefill and tiled recurrence, in the type the checkpoint states (`mamba_ssm_dtype`), else
    /// in the activations' type.
    pub fn gated_delta(&self, activations: DType) -> GatedDeltaConfig {
        GatedDeltaConfig {
            key_heads: self.linear_num_key_heads,
            key_dim: self.linear_key_head_dim,
            value_heads: self.linear_num_value_heads,
            value_dim: self.linear_value_head_dim,
            width: self.linear_conv_kernel_dim,
            eps: self.rms_norm_eps,
            sigmoid_gate: false,
            axes: axes::KEY_VALUE,
            state: self.mamba_ssm_dtype.unwrap_or(activations),
        }
    }

    /// The key/value heads a rank the mesh `mesh` places holds of an attention layer: its block
    /// of them, or the one head consecutive ranks share when the tensor split exceeds them
    /// (`layers::nn::kv_split`), as its attention projects them; none for a split the rule
    /// refuses, which the layers refuse when they open.
    pub fn kv_heads(&self, mesh: &DeviceMesh) -> Slice {
        let total = self.num_key_value_heads;
        kv_split(mesh.tensor, self.num_attention_heads, total).map_or(
            Slice {
                extent: total,
                start: 0,
                count: 0,
            },
            |kv| Slice::of(kv, total),
        )
    }

    /// The attention layers among `layers` on the rank `mesh` places, the key/value heads the
    /// rank keeps of each and their width: what the appended context of their keys and values
    /// is declared by (`layers::nn::attention_context`).
    pub fn attention_heads(
        &self,
        layers: Range<usize>,
        mesh: &DeviceMesh,
    ) -> (usize, Slice, usize) {
        (
            self.layers_of(layers, LayerType::FullAttention),
            self.kv_heads(mesh),
            self.head_dim,
        )
    }

    /// The gated delta layers among `layers` on the rank `mesh` places, over activations of
    /// `activations`: their config, their count, and the tensor split each splits its heads
    /// over, from which the model declares their overwritten context
    /// ([`GatedDeltaConfig::context`]).
    pub fn gated_delta_layers(
        &self,
        layers: Range<usize>,
        mesh: &DeviceMesh,
        activations: DType,
    ) -> (GatedDeltaConfig, usize, Split) {
        (
            self.gated_delta(activations),
            self.layers_of(layers, LayerType::LinearAttention),
            mesh.tensor,
        )
    }

    pub fn dtype(&self) -> DType {
        match self.torch_dtype.as_deref() {
            Some("float16" | "f16") => DType::F16,
            Some("float32" | "f32") => DType::F32,
            _ => DType::Bf16,
        }
    }
}

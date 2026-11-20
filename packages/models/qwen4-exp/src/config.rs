//! The fields of `config.json` the model reads.

use layers::nn::{GatedDeltaConfig, NgramConfig, PleConfig, Rotary};
use layers::ops::axes;
use serde::Deserialize;
use uniserve::prelude::{DType, Error, Result};

/// A Qwen3.8 Flash Next checkpoint's configuration (`Qwen4ExpConfig`), whose language model's
/// fields are under `text_config`.
#[derive(Clone, Debug, Deserialize)]
pub struct Config {
    pub text_config: TextConfig,
}

/// What a layer mixes its tokens with (`layer_types`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LayerType {
    /// A gated delta network over the request's overwritten state.
    LinearAttention,
    /// Indexed attention over the request's appended keys and values.
    FullAttention,
}

/// The rotary embedding's parameters (`rope_parameters`).
#[derive(Clone, Debug, Deserialize)]
pub struct RopeParameters {
    pub rope_theta: f32,
    /// The share of a head's channels the embedding rotates.
    pub partial_rotary_factor: f32,
    /// The frequencies of the rotated channels each M-RoPE axis (time, row, column) turns by,
    /// dealt to the axes in turn.
    pub mrope_section: Vec<usize>,
}

/// The language model's configuration (`Qwen4ExpTextConfig`).
#[derive(Clone, Debug, Deserialize)]
pub struct TextConfig {
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub layer_types: Vec<LayerType>,
    pub vocab_size: usize,
    pub rms_norm_eps: f32,
    /// The end-of-text token, which stops an n-gram and stands for the ids before a request.
    pub eos_token_id: u32,

    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub rope_parameters: RopeParameters,

    pub linear_num_key_heads: usize,
    pub linear_num_value_heads: usize,
    pub linear_key_head_dim: usize,
    pub linear_value_head_dim: usize,
    pub linear_conv_kernel_dim: usize,
    /// The gated delta networks' output gate: `sigmoid` or `silu`.
    pub output_gate_type: String,

    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub moe_intermediate_size: usize,
    pub shared_expert_intermediate_size: usize,

    /// Residual streams (`C`) and the rank of a hyper-connection's gate.
    pub hc_count: usize,
    pub hc_lowrank: usize,

    /// Index query heads, the width of an index head and of an index key, the tokens a query
    /// selects, and the tokens one compressed key stands for.
    pub indexer_n_heads: usize,
    pub indexer_head_dim: usize,
    pub indexer_budget: usize,
    pub indexer_compress_ratio: usize,

    /// The decoder layers that hold a PLE layer, one-based.
    pub ple_layer_ids: Vec<usize>,
    /// The width of the n-gram embedding's concatenated head rows.
    pub ple_embed_dim: usize,
    /// Taps of a PLE layer's convolution, whose dilation is the n-gram size.
    pub ple_conv_kernel_size: usize,
    /// The longest n-gram hashed, and the heads of one n-gram length.
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    /// Shards the checkpoint stores the n-gram table in.
    pub split_ngram_parts: usize,

    /// The multi-token-prediction layers the checkpoint carries: its drafter.
    #[serde(default)]
    pub mtp_num_hidden_layers: usize,
    #[serde(default, alias = "dtype")]
    pub torch_dtype: Option<String>,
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

    /// Each decoder layer's `(index, kind, ordinal, ple)`, where `ordinal` counts earlier layers
    /// of the same kind and `ple` is its dense PLE layer id, if any.
    pub fn layer_kinds(&self) -> Vec<(usize, LayerType, usize, Option<usize>)> {
        let mut ordinals = [0usize; 2];
        self.layer_types
            .iter()
            .enumerate()
            .map(|(index, &kind)| {
                let ordinal = ordinals[kind as usize];
                ordinals[kind as usize] += 1;
                (index, kind, ordinal, self.ple(index))
            })
            .collect()
    }

    /// The channels of a head the rotary embedding turns.
    pub fn rotary_dim(&self) -> usize {
        (self.head_dim as f32 * self.rope_parameters.partial_rotary_factor) as usize
    }

    /// The number of M-RoPE coordinate axes.
    pub fn mrope_axes(&self) -> usize {
        self.rope_parameters.mrope_section.len()
    }

    /// The sectioned interleaved M-RoPE rotary table for this configuration.
    pub fn rotary(&self) -> Result<Rotary> {
        let rope = &self.rope_parameters;
        Rotary::interleaved(rope.rope_theta, self.rotary_dim(), &rope.mrope_section)
    }

    /// The decoder layers of `kind`.
    pub fn layers_of(&self, kind: LayerType) -> usize {
        self.layer_types
            .iter()
            .filter(|layer| **layer == kind)
            .count()
    }

    /// The gated delta networks' shape and numerics: each value head's matrix stored
    /// `[value_dim, key_dim]`, as vLLM keeps it.
    pub fn gated_delta(&self) -> GatedDeltaConfig {
        GatedDeltaConfig {
            key_heads: self.linear_num_key_heads,
            key_dim: self.linear_key_head_dim,
            value_heads: self.linear_num_value_heads,
            value_dim: self.linear_value_head_dim,
            width: self.linear_conv_kernel_dim,
            eps: self.rms_norm_eps,
            sigmoid_gate: self.output_gate_type == "sigmoid",
            axes: axes::VALUE_KEY,
        }
    }

    /// The zero-based dense id of the PLE layer decoder layer `layer` holds: its rank among the
    /// layers that hold one.
    pub fn ple(&self, layer: usize) -> Option<usize> {
        self.ple_layer_ids
            .iter()
            .position(|held| *held == layer + 1)
    }

    /// The ids before a token its n-grams read.
    pub fn history(&self) -> usize {
        self.ngram_size - 1
    }

    /// Hash heads of one token, and the elements of one head's row.
    pub fn ngram_heads(&self) -> (usize, usize) {
        self.ngram_config().heads()
    }

    /// Shared [`NgramConfig`] for this model's PLE n-gram embedding tables.
    pub fn ngram_config(&self) -> NgramConfig {
        NgramConfig {
            ngram_size: self.ngram_size,
            heads_per_ngram: self.heads_per_ngram,
            embed_dim: self.ple_embed_dim,
            split_parts: self.split_ngram_parts,
            eos_token_id: self.eos_token_id,
        }
    }

    /// Shared [`PleConfig`] for each PLE layer.
    pub fn ple_config(&self) -> PleConfig {
        PleConfig {
            ngram: self.ngram_config(),
            hidden_size: self.hidden_size,
            streams: self.hc_count,
            conv_kernel_size: self.ple_conv_kernel_size,
            rms_norm_eps: self.rms_norm_eps,
        }
    }

    /// The width of the hyper-connected streams, `C · H`.
    pub fn streams_width(&self) -> usize {
        self.hc_count * self.hidden_size
    }

    /// Groups a query selects: the budget over the tokens of one group.
    pub fn block_topk(&self) -> usize {
        self.indexer_budget / self.indexer_compress_ratio
    }

    /// Positions one query may attend: its selected groups' tokens and its unfinished group's.
    pub fn selection(&self) -> usize {
        self.indexer_budget + self.indexer_compress_ratio - 1
    }

    /// Raw index keys a request's ring keeps: the group open at the last committed token,
    /// rounded up to whole groups.
    pub fn ring_capacity(&self) -> usize {
        self.indexer_compress_ratio
            .next_multiple_of(self.indexer_compress_ratio)
    }

    /// The bytes one position takes over every attention layer on a rank that holds `kv_heads`
    /// key/value heads, activations of `element` bytes: its keys and values, and its share of an
    /// index key, which every rank keeps.
    pub fn attention_bytes(&self, kv_heads: usize, element: usize) -> usize {
        let index = self.indexer_head_dim * element / self.indexer_compress_ratio;

        self.layers_of(LayerType::FullAttention) * (2 * kv_heads * self.head_dim * element + index)
    }

    /// The bytes one request's state takes over every gated delta layer on a rank of a tensor
    /// split of `parts`.
    pub fn gated_delta_bytes(&self, parts: usize, element: usize) -> usize {
        self.layers_of(LayerType::LinearAttention) * self.gated_delta().layer_bytes(parts, element)
    }

    /// The bytes one request's PLE convolution windows take: the last `(taps − 1) · n` inputs
    /// of the streams' width.
    pub fn ple_bytes(&self, element: usize) -> usize {
        let window = (self.ple_conv_kernel_size - 1) * self.ngram_size;

        self.ple_layer_ids.len() * window * self.streams_width() * element
    }

    /// The bytes one request's rings take: each attention layer's raw index keys and their
    /// rotary coordinates, `capacity` of each, a coordinate row of the axes padded to a power of
    /// two of I32 lanes, as the base's ring keeps them.
    pub fn ring_bytes(&self, element: usize) -> usize {
        let axes = self.rope_parameters.mrope_section.len();
        let row = self.indexer_head_dim * element + axes.max(1).next_power_of_two() * 4;

        self.layers_of(LayerType::FullAttention) * self.ring_capacity() * row
    }

    pub fn dtype(&self) -> DType {
        match self.torch_dtype.as_deref() {
            Some("float16" | "f16") => DType::F16,
            Some("float32" | "f32") => DType::F32,
            _ => DType::Bf16,
        }
    }
}

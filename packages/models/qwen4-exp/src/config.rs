//! The fields of `config.json` the model reads.

use layers::quantization::Quantization;
use layers::nn::{GatedDeltaConfig, NgramConfig, PleConfig, Rotary};
use layers::ops::{INDEX_KEYS, KEYS, RING_KEYS, RING_POSITIONS, VALUES, WINDOW, axes};
use serde::Deserialize;
use evoserve::context::Context;
use evoserve::prelude::{DType, Error, Result, Split};

/// A Qwen3.8 Flash Next checkpoint's configuration (`Qwen4ExpConfig`), whose language model's
/// fields are under `text_config`.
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
    /// The element type the checkpoint keeps its gated delta rules' state matrices in
    /// (`mamba_ssm_dtype`, `float32` in the released checkpoints); `None` where it states none.
    #[serde(default, deserialize_with = "layers::nn::state_dtype")]
    pub mamba_ssm_dtype: Option<DType>,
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

    /// The gated delta networks' shape and numerics over activations of `activations`: each
    /// value head's matrix stored `[value_dim, key_dim]`, as vLLM keeps it, in the type the
    /// checkpoint states (`mamba_ssm_dtype`), else in the activations' type.
    pub fn gated_delta(&self, activations: DType) -> GatedDeltaConfig {
        GatedDeltaConfig {
            key_heads: self.linear_num_key_heads,
            key_dim: self.linear_key_head_dim,
            value_heads: self.linear_num_value_heads,
            value_dim: self.linear_value_head_dim,
            width: self.linear_conv_kernel_dim,
            eps: self.rms_norm_eps,
            sigmoid_gate: self.output_gate_type == "sigmoid",
            axes: axes::VALUE_KEY,
            state: self.mamba_ssm_dtype.unwrap_or(activations),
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

    /// The appended context of every attention layer on a rank that holds `kv_heads` key/value
    /// heads, in `dtype`: each position's keys and values, and the index key of each group of
    /// `indexer_compress_ratio` positions, which every rank keeps.
    pub fn attention_context(&self, kv_heads: usize, dtype: DType) -> Context {
        self.attention_layers_context(self.layers_of(LayerType::FullAttention), kv_heads, dtype)
    }

    /// The appended context of `layers` attention layers ([`Self::attention_context`]): the
    /// decoder stack's, or the drafter's one layer.
    pub fn attention_layers_context(
        &self,
        layers: usize,
        kv_heads: usize,
        dtype: DType,
    ) -> Context {
        let entry = [kv_heads, self.head_dim];

        Context::append(
            layers,
            &[
                (KEYS, dtype, &entry),
                (VALUES, dtype, &entry),
                (INDEX_KEYS, dtype, &[self.indexer_head_dim]),
            ],
        )
        .every(INDEX_KEYS, self.indexer_compress_ratio)
    }

    /// The overwritten context of every gated delta layer on a rank of the tensor split
    /// `tensor`: its convolution windows in the activations' type `dtype`, its state matrices in
    /// the type [`Self::gated_delta`] states.
    pub fn gated_delta_context(&self, tensor: Split, dtype: DType) -> Context {
        self.gated_delta(dtype)
            .context(self.layers_of(LayerType::LinearAttention), tensor, dtype)
    }

    /// The overwritten context of the PLE convolutions: each PLE layer keeps a request's last
    /// `(taps − 1) · n` inputs of the streams' width, in `dtype`.
    pub fn ple_context(&self, dtype: DType) -> Context {
        let window = (self.ple_conv_kernel_size - 1) * self.ngram_size;

        Context::overwrite(
            self.ple_layer_ids.len(),
            &[(WINDOW, dtype, &[window, self.streams_width()])],
        )
    }

    /// The overwritten context of the rings: each attention layer keeps `capacity` of a
    /// request's raw index keys in `dtype` and their rotary coordinates, a row of the axes padded
    /// to a power of two of I32 lanes.
    pub fn ring_context(&self, dtype: DType) -> Context {
        self.rings_context(
            self.layers_of(LayerType::FullAttention),
            self.ring_capacity(),
            dtype,
        )
    }

    /// The overwritten context of the rings of `layers` attention layers of `capacity` rows each
    /// ([`Self::ring_context`]): the decoder stack's, or the drafter's one layer.
    pub fn rings_context(&self, layers: usize, capacity: usize, dtype: DType) -> Context {
        let lanes = self
            .rope_parameters
            .mrope_section
            .len()
            .max(1)
            .next_power_of_two();

        Context::overwrite(
            layers,
            &[
                (RING_KEYS, dtype, &[capacity, self.indexer_head_dim]),
                (RING_POSITIONS, DType::I32, &[capacity, lanes]),
            ],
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

//! The fields of `config.json` the model reads.

use hlse::context::{AxisRange, Context};
use hlse::prelude::{DType, Result, Split};
use layers::nn::{
    AttentionConfig, GatedDeltaConfig, LinearAttentionConfig, MtpConfig, NgramConfig, PleConfig,
    Rotary, SparseMoeConfig,
};
pub use layers::nn::{LayerType, RopeParameters};
use layers::ops::{INDEX_KEYS, KEYS, RING_KEYS, RING_POSITIONS, VALUES, WINDOW, axes};
use layers::quantization::Quantization;
use serde::Deserialize;

use crate::fused::{IndexedShape, StreamShape};

/// A Qwen3.8 Flash Next checkpoint's configuration (`Qwen4ExpConfig`), whose language model's
/// fields are under `text_config`.
#[derive(Clone, Debug, Deserialize)]
pub struct Config {
    pub text_config: TextConfig,
    /// How the checkpoint stores its projections (`quantization_config`), normalized as read.
    #[serde(default, rename = "quantization_config")]
    pub quantization: Quantization,
}

/// Residual stream count and gate bottleneck rank for Qwen3.8 Flash Next hyper-connections.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
pub struct HyperConfig {
    /// Residual streams (`C`).
    pub hc_count: usize,
    /// Rank of a hyper-connection's gate projection.
    pub hc_lowrank: usize,
}

impl HyperConfig {
    /// Width of the packed hyper-connected streams, `C · H`.
    #[must_use]
    pub const fn streams_width(self, hidden_size: usize) -> usize {
        self.hc_count * hidden_size
    }

    /// Shape descriptor for fused hyper-connection operators.
    #[must_use]
    pub const fn stream_shape(self, hidden_size: usize) -> StreamShape {
        StreamShape {
            streams: self.hc_count,
            hidden: hidden_size,
            rank: self.hc_lowrank,
        }
    }
}

/// Sparse-attention indexer dimensions for Qwen3.8 Flash Next.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
pub struct IndexerConfig {
    pub indexer_n_heads: usize,
    #[serde(default = "single_index_kv_head")]
    pub indexer_kv_heads: usize,
    pub indexer_head_dim: usize,
    pub indexer_budget: usize,
    pub indexer_compress_ratio: usize,
}

fn single_index_kv_head() -> usize {
    1
}

impl IndexerConfig {
    /// Groups a query selects: the budget over the tokens of one group.
    #[must_use]
    pub const fn block_topk(self) -> usize {
        self.indexer_budget / self.indexer_compress_ratio
    }

    /// Positions one query may attend: its selected groups' tokens and its unfinished group's.
    #[must_use]
    pub const fn selection(self) -> usize {
        self.indexer_budget + self.indexer_compress_ratio - 1
    }

    /// Raw index keys a request's ring keeps: one group of `indexer_compress_ratio` positions.
    #[must_use]
    pub const fn ring_capacity(self) -> usize {
        self.indexer_compress_ratio
    }

    /// Fused indexed-attention shape pairing `attention` with this indexer, rotary geometry, and
    /// ring `capacity`.
    #[must_use]
    pub const fn shape(
        self,
        attention: AttentionConfig,
        rotary_dim: usize,
        mrope_axes: usize,
        capacity: usize,
    ) -> IndexedShape {
        IndexedShape {
            heads: attention.num_attention_heads,
            kv_heads: attention.num_key_value_heads,
            head_dim: attention.head_dim,
            index_heads: self.indexer_n_heads,
            index_kv_heads: self.indexer_kv_heads,
            index_dim: self.indexer_head_dim,
            ratio: self.indexer_compress_ratio,
            budget: self.indexer_budget,
            rotary_dim,
            mrope_axes,
            capacity,
        }
    }
}

/// Checkpoint PLE (n-gram embedding + dilated convolution) parameters for Qwen3.8 Flash Next.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
pub struct PleModelConfig {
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
}

impl PleModelConfig {
    /// Zero-based dense PLE layer id for decoder layer `layer`, if it holds one.
    #[must_use]
    pub fn layer_id(&self, layer: usize) -> Option<usize> {
        self.ple_layer_ids
            .iter()
            .position(|held| *held == layer + 1)
    }

    /// Token ids before a token its n-grams read.
    #[must_use]
    pub const fn history(&self) -> usize {
        self.ngram_size - 1
    }

    /// Shared [`NgramConfig`] for this model's PLE n-gram embedding tables.
    #[must_use]
    pub const fn ngram_config(&self, eos_token_id: u32) -> NgramConfig {
        NgramConfig {
            ngram_size: self.ngram_size,
            heads_per_ngram: self.heads_per_ngram,
            embed_dim: self.ple_embed_dim,
            split_parts: self.split_ngram_parts,
            eos_token_id,
        }
    }

    /// Shared [`PleConfig`] for each PLE layer.
    #[must_use]
    pub const fn ple_config(
        &self,
        hidden_size: usize,
        streams: usize,
        rms_norm_eps: f32,
        eos_token_id: u32,
    ) -> PleConfig {
        PleConfig {
            ngram: self.ngram_config(eos_token_id),
            hidden_size,
            streams,
            conv_kernel_size: self.ple_conv_kernel_size,
            rms_norm_eps,
        }
    }

    /// Overwritten context of the PLE convolution windows over streams of `streams_width`.
    /// Every tensor-parallel rank computes the same reduced n-gram streams and keeps the full
    /// window (`AxisRange::whole(streams_width)`), so cross-TP handoffs copy it cleanly.
    #[must_use]
    pub fn context(&self, streams_width: usize, dtype: DType) -> Context {
        let window = (self.ple_conv_kernel_size - 1) * self.ngram_size;
        Context::overwrite(
            self.ple_layer_ids.len(),
            &[(WINDOW, dtype, &[window, streams_width])],
        )
        .shard(WINDOW, 1, &[AxisRange::whole(streams_width)])
    }
}

/// The language model's configuration (`Qwen4ExpTextConfig`), composed along its numerical
/// submodules (attention, rotary, linear gated delta, sparse MoE, hyper-connections, indexer,
/// PLE, and MTP).
#[derive(Clone, Debug, Deserialize)]
pub struct TextConfig {
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub layer_types: Vec<LayerType>,
    pub vocab_size: usize,
    pub rms_norm_eps: f32,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    #[serde(default)]
    pub attention_bias: bool,
    #[serde(default)]
    pub mtp_use_dedicated_embeddings: bool,
    #[serde(default)]
    pub hidden_act: Option<String>,
    /// The end-of-text token, which stops an n-gram and stands for the ids before a request.
    pub eos_token_id: u32,

    #[serde(flatten)]
    pub attention: AttentionConfig,
    pub rope_parameters: RopeParameters,
    #[serde(flatten)]
    pub linear: LinearAttentionConfig,
    #[serde(flatten)]
    pub moe: SparseMoeConfig,
    #[serde(flatten)]
    pub hyper: HyperConfig,
    #[serde(flatten)]
    pub indexer: IndexerConfig,
    #[serde(flatten)]
    pub ple: PleModelConfig,
    #[serde(flatten)]
    pub mtp: MtpConfig,

    /// The element type the model computes in (`torch_dtype`, or `dtype`; BF16 when unstated).
    #[serde(
        rename = "torch_dtype",
        alias = "dtype",
        default = "layers::precision::unstated",
        deserialize_with = "layers::precision::dtype"
    )]
    pub dtype: DType,
}

impl TextConfig {
    /// Checks that the declared layer types match `num_hidden_layers` and that every structural
    /// and numerical boundary of the configuration is valid.
    pub fn validate(&self) -> Result<()> {
        use hlse::Error;

        LayerType::validate(&self.layer_types, self.num_hidden_layers)?;
        if self.hidden_size == 0 || self.num_hidden_layers == 0 || self.vocab_size == 0 {
            return Err(Error::new(format!(
                "Qwen4Exp requires positive hidden_size ({}), num_hidden_layers ({}), and \
                 vocab_size ({})",
                self.hidden_size, self.num_hidden_layers, self.vocab_size
            )));
        }
        if !self.rms_norm_eps.is_finite() || self.rms_norm_eps <= 0.0 {
            return Err(Error::new(format!(
                "Qwen4Exp requires finite positive rms_norm_eps, got {}",
                self.rms_norm_eps
            )));
        }
        if self.attention_bias {
            return Err(Error::new(
                "Qwen4Exp does not support attention_bias = true",
            ));
        }
        if self.mtp_use_dedicated_embeddings {
            return Err(Error::new(
                "Qwen4Exp MTP shares target embeddings (mtp_use_dedicated_embeddings = true is \
                 unsupported)",
            ));
        }
        if let Some(act) = self.hidden_act.as_deref()
            && act != "silu"
        {
            return Err(Error::new(format!(
                "Qwen4Exp supports hidden_act = \"silu\", got {act:?}"
            )));
        }
        let attn = self.attention;
        if attn.num_attention_heads == 0
            || attn.num_key_value_heads == 0
            || attn.head_dim == 0
            || !attn
                .num_attention_heads
                .is_multiple_of(attn.num_key_value_heads)
        {
            return Err(Error::new(format!(
                "Qwen4Exp invalid attention geometry: heads={}, kv_heads={}, head_dim={}",
                attn.num_attention_heads, attn.num_key_value_heads, attn.head_dim
            )));
        }
        let rotary_dim = self.rotary_dim();
        if !self.rope_parameters.rope_theta.is_finite()
            || self.rope_parameters.rope_theta <= 0.0
            || rotary_dim == 0
            || rotary_dim > attn.head_dim
            || !rotary_dim.is_multiple_of(2)
        {
            return Err(Error::new(format!(
                "Qwen4Exp invalid rotary parameters: theta={}, rotary_dim={rotary_dim}, \
                 head_dim={}",
                self.rope_parameters.rope_theta, attn.head_dim
            )));
        }
        let lin = &self.linear;
        if lin.linear_num_key_heads == 0
            || lin.linear_num_value_heads == 0
            || !lin
                .linear_num_value_heads
                .is_multiple_of(lin.linear_num_key_heads)
            || lin.linear_key_head_dim == 0
            || lin.linear_value_head_dim == 0
            || lin.linear_conv_kernel_dim == 0
        {
            return Err(Error::new(format!(
                "Qwen4Exp invalid linear attention geometry: key_heads={}, value_heads={}, \
                 key_dim={}, value_dim={}, conv_kernel={}",
                lin.linear_num_key_heads,
                lin.linear_num_value_heads,
                lin.linear_key_head_dim,
                lin.linear_value_head_dim,
                lin.linear_conv_kernel_dim
            )));
        }
        let moe = self.moe;
        if moe.routed.num_experts == 0
            || moe.routed.num_experts_per_tok == 0
            || moe.routed.num_experts_per_tok > moe.routed.num_experts
            || moe.routed.moe_intermediate_size == 0
            || moe.shared_expert_intermediate_size == 0
        {
            return Err(Error::new(format!(
                "Qwen4Exp invalid MoE geometry: experts={}, top_k={}, moe_inter={}, \
                 shared_inter={}",
                moe.routed.num_experts,
                moe.routed.num_experts_per_tok,
                moe.routed.moe_intermediate_size,
                moe.shared_expert_intermediate_size
            )));
        }
        if self.hyper.hc_count == 0 || self.hyper.hc_lowrank == 0 {
            return Err(Error::new(format!(
                "hyper-connection requires positive hc_count and hc_lowrank, got ({}, {})",
                self.hyper.hc_count, self.hyper.hc_lowrank
            )));
        }
        if self.indexer.indexer_n_heads == 0 || self.indexer.indexer_head_dim == 0 {
            return Err(Error::new(format!(
                "Qwen4Exp indexer requires positive indexer_n_heads ({}) and indexer_head_dim ({})",
                self.indexer.indexer_n_heads, self.indexer.indexer_head_dim
            )));
        }
        if self.indexer.indexer_kv_heads != 1 {
            return Err(Error::new(format!(
                "Qwen4Exp indexer requires indexer_kv_heads = 1, got {}",
                self.indexer.indexer_kv_heads
            )));
        }
        if self.indexer.indexer_compress_ratio == 0
            || self.indexer.indexer_budget == 0
            || !self
                .indexer
                .indexer_budget
                .is_multiple_of(self.indexer.indexer_compress_ratio)
        {
            return Err(Error::new(format!(
                "indexer_budget ({}) must be a positive multiple of indexer_compress_ratio ({})",
                self.indexer.indexer_budget, self.indexer.indexer_compress_ratio
            )));
        }
        if self.ple.ngram_size == 0
            || self.ple.ple_conv_kernel_size == 0
            || self.ple.heads_per_ngram == 0
            || self.ple.ple_embed_dim == 0
            || self.ple.split_ngram_parts == 0
        {
            return Err(Error::new(format!(
                "PLE requires positive ngram_size ({}), ple_conv_kernel_size ({}), \
                 heads_per_ngram ({}), ple_embed_dim ({}), and split_ngram_parts ({})",
                self.ple.ngram_size,
                self.ple.ple_conv_kernel_size,
                self.ple.heads_per_ngram,
                self.ple.ple_embed_dim,
                self.ple.split_ngram_parts
            )));
        }
        let mut seen_ple = Vec::with_capacity(self.ple.ple_layer_ids.len());
        for &id in &self.ple.ple_layer_ids {
            if id == 0 || id > self.num_hidden_layers || seen_ple.contains(&id) {
                return Err(Error::new(format!(
                    "PLE ple_layer_ids entry {id} must be unique in 1..={}",
                    self.num_hidden_layers
                )));
            }
            seen_ple.push(id);
        }
        Ok(())
    }

    /// Each decoder layer's `(index, kind, ordinal, ple)`, where `ordinal` counts earlier layers
    /// of the same kind and `ple` is its dense PLE layer id, if any.
    pub fn layer_kinds(&self) -> Vec<(usize, LayerType, usize, Option<usize>)> {
        LayerType::indexed(&self.layer_types, 0..self.layer_types.len())
            .into_iter()
            .map(|(index, kind, ordinal)| (index, kind, ordinal, self.ple.layer_id(index)))
            .collect()
    }

    /// The channels of a head the rotary embedding turns.
    pub fn rotary_dim(&self) -> usize {
        self.rope_parameters.rotary_dim(self.attention.head_dim)
    }

    /// The sectioned interleaved M-RoPE rotary table for this configuration.
    pub fn rotary(&self) -> Result<Rotary> {
        self.rope_parameters.rotary(self.attention.head_dim)
    }

    /// The decoder layers of `kind`.
    pub fn layers_of(&self, kind: LayerType) -> usize {
        kind.count(&self.layer_types)
    }

    /// The gated delta networks' shape and numerics over activations of `activations`: each
    /// value head's matrix stored `[value_dim, key_dim]`, as vLLM keeps it, in the type the
    /// checkpoint states (`mamba_ssm_dtype`), else in the activations' type.
    pub fn gated_delta(&self, activations: DType) -> GatedDeltaConfig {
        self.linear
            .gated_delta(self.rms_norm_eps, axes::VALUE_KEY, activations)
    }

    /// Shared [`PleConfig`] for each PLE layer.
    pub fn ple_config(&self) -> PleConfig {
        self.ple.ple_config(
            self.hidden_size,
            self.hyper.hc_count,
            self.rms_norm_eps,
            self.eos_token_id,
        )
    }

    /// The appended context of every attention layer on a rank that holds `kv_heads` of the
    /// layer's key/value heads, in `dtype`.
    pub fn attention_context(&self, kv_heads: AxisRange, dtype: DType) -> Context {
        self.attention_layers_context(self.layers_of(LayerType::FullAttention), kv_heads, dtype)
    }

    /// The appended context of `layers` attention layers ([`Self::attention_context`]): the
    /// decoder stack's, or the drafter's one layer.
    ///
    /// Keys and values are split across tensor-parallel ranks by `kv_heads`, while the indexer is
    /// replicated on every rank (`AxisRange::whole(indexer_head_dim)`), so cross-TP handoffs map
    /// every field without treating any of them as rank-local.
    pub fn attention_layers_context(
        &self,
        layers: usize,
        kv_heads: AxisRange,
        dtype: DType,
    ) -> Context {
        let entry = [kv_heads.count, self.attention.head_dim];

        Context::append(
            layers,
            &[
                (KEYS, dtype, &entry),
                (VALUES, dtype, &entry),
                (INDEX_KEYS, dtype, &[self.indexer.indexer_head_dim]),
            ],
        )
        .every(INDEX_KEYS, self.indexer.indexer_compress_ratio)
        .shard(KEYS, 0, &[kv_heads])
        .shard(VALUES, 0, &[kv_heads])
        .shard(
            INDEX_KEYS,
            0,
            &[AxisRange::whole(self.indexer.indexer_head_dim)],
        )
    }

    /// The overwritten context of every gated delta layer on a rank of the tensor split `tensor`.
    pub fn gated_delta_context(&self, tensor: Split, dtype: DType) -> Context {
        self.gated_delta(dtype)
            .context(self.layers_of(LayerType::LinearAttention), tensor, dtype)
    }

    /// The overwritten context of the PLE convolutions.
    pub fn ple_context(&self, dtype: DType) -> Context {
        self.ple
            .context(self.hyper.streams_width(self.hidden_size), dtype)
    }

    /// The overwritten context of the rings of all full-attention decoder layers.
    pub fn ring_context(&self, dtype: DType) -> Context {
        self.rings_context(
            self.layers_of(LayerType::FullAttention),
            self.indexer.ring_capacity(),
            dtype,
        )
    }

    /// The overwritten context of the rings of `layers` attention layers of `capacity` rows each.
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
                (RING_KEYS, dtype, &[capacity, self.indexer.indexer_head_dim]),
                (RING_POSITIONS, DType::I32, &[capacity, lanes]),
            ],
        )
        .shard(
            RING_KEYS,
            1,
            &[AxisRange::whole(self.indexer.indexer_head_dim)],
        )
        .shard(RING_POSITIONS, 1, &[AxisRange::whole(lanes)])
    }
}

#[cfg(test)]
mod tests {
    use hlse::interface::Interface;
    use hlse::{Error, Result as SdkResult};

    use super::*;

    struct ConfigOnly(&'static str);

    impl hlse::objects::Checkpoint for ConfigOnly {
        fn file(&self, name: &str) -> SdkResult<Vec<u8>> {
            match name {
                "config.json" => Ok(self.0.as_bytes().to_vec()),
                _ => Err(Error::new(format!("missing {name}"))),
            }
        }
        fn format(&self) -> String {
            "safetensors".to_owned()
        }
        fn chat(&self) -> SdkResult<hlse::processor::ChatOptions> {
            Ok(hlse::processor::ChatOptions::default())
        }
    }

    impl hlse::base::test_objects::Dispatcher for ConfigOnly {
        fn call(&mut self, _: u32, _: &str, method: u32, input: &[u8]) -> SdkResult<Vec<u8>> {
            <dyn hlse::objects::Checkpoint as Interface>::dispatch(self, method, input)
        }

        fn startup(&mut self, _: &str) -> SdkResult<u32> {
            Err(Error::new("unused"))
        }
    }

    #[test]
    fn parses_flattened_qwen4_exp_text_config() {
        const JSON: &str = r#"{
            "text_config": {
                "hidden_size": 4096,
                "num_hidden_layers": 2,
                "layer_types": ["linear_attention", "full_attention"],
                "vocab_size": 152064,
                "rms_norm_eps": 1e-6,
                "eos_token_id": 151645,
                "num_attention_heads": 32,
                "num_key_value_heads": 4,
                "head_dim": 128,
                "rope_parameters": {
                    "rope_theta": 1000000.0,
                    "partial_rotary_factor": 0.25,
                    "mrope_section": [8, 4, 4]
                },
                "linear_num_key_heads": 16,
                "linear_num_value_heads": 32,
                "linear_key_head_dim": 128,
                "linear_value_head_dim": 128,
                "linear_conv_kernel_dim": 4,
                "output_gate_type": "sigmoid",
                "mamba_ssm_dtype": "float32",
                "num_experts": 128,
                "num_experts_per_tok": 8,
                "moe_intermediate_size": 1024,
                "shared_expert_intermediate_size": 2048,
                "hc_count": 4,
                "hc_lowrank": 64,
                "indexer_n_heads": 8,
                "indexer_head_dim": 64,
                "indexer_budget": 1024,
                "indexer_compress_ratio": 16,
                "ple_layer_ids": [1],
                "ple_embed_dim": 256,
                "ple_conv_kernel_size": 4,
                "ngram_size": 3,
                "heads_per_ngram": 8,
                "split_ngram_parts": 4,
                "mtp_num_hidden_layers": 1,
                "torch_dtype": "bfloat16"
            }
        }"#;
        let (_, config) = hlse::base::test_objects::scope(Box::new(ConfigOnly(JSON)), || {
            hlse::checkpoint::lend_checkpoint(1, |cp| cp.config::<Config>())
        });
        let config = config.expect("valid Qwen4Exp HF config");
        let text = &config.text_config;
        text.validate().unwrap();
        assert_eq!(text.attention.num_attention_heads, 32);
        assert_eq!(text.attention.num_key_value_heads, 4);
        assert!(text.gated_delta(DType::Bf16).sigmoid_gate);
        assert_eq!(text.gated_delta(DType::Bf16).state, DType::F32);
        assert_eq!(text.moe.routed.num_experts, 128);
        assert_eq!(text.moe.shared_expert_intermediate_size, 2048);
        assert_eq!(text.hyper.streams_width(text.hidden_size), 16384);
        assert_eq!(text.indexer.block_topk(), 64);
        assert_eq!(text.ple.layer_id(0), Some(0));
        assert_eq!(text.ple.layer_id(1), None);
        assert_eq!(text.ple.history(), 2);
        assert!(text.mtp.enabled());
        text.mtp.expect_layers("Qwen3.8 Flash Next", 1).unwrap();

        // Every attention, PLE, ring, and MTP context field must declare an explicit tensor-parallel
        // shard (head slice for KV, `AxisRange::whole` for replicated indexer/PLE/ring tensors) so
        // cross-TP handoffs (e.g. TP8 <-> TP4) map every field without `Part::local` refusals.
        let kv_tp8 = AxisRange::of(
            layers::nn::kv_split(
                Split { index: 5, parts: 8 },
                text.attention.num_attention_heads,
                text.attention.num_key_value_heads,
            )
            .unwrap(),
            text.attention.num_key_value_heads,
        );
        assert_eq!(
            kv_tp8,
            AxisRange {
                extent: 4,
                start: 2,
                count: 1
            }
        );

        let kv = text.attention_context(kv_tp8, DType::Bf16);
        assert_eq!(kv.fields().len(), 3);
        assert_eq!(kv.shard_of(0).unwrap().slices, [kv_tp8]);
        assert_eq!(kv.shard_of(1).unwrap().slices, [kv_tp8]);
        assert_eq!(
            kv.shard_of(2).unwrap().slices,
            [AxisRange::whole(text.indexer.indexer_head_dim)]
        );

        let mtp_kv = text.attention_layers_context(1, kv_tp8, DType::Bf16);
        assert!((0..mtp_kv.fields().len()).all(|i| mtp_kv.shard_of(i).is_some()));

        let ple = text.ple_context(DType::Bf16);
        assert_eq!(ple.fields().len(), 1);
        assert_eq!(
            ple.shard_of(0).unwrap().slices,
            [AxisRange::whole(text.hyper.streams_width(text.hidden_size))]
        );

        let ring = text.ring_context(DType::Bf16);
        assert_eq!(ring.fields().len(), 2);
        assert_eq!(
            ring.shard_of(0).unwrap().slices,
            [AxisRange::whole(text.indexer.indexer_head_dim)]
        );
        assert_eq!(ring.shard_of(1).unwrap().slices, [AxisRange::whole(4)]);

        assert!(!text.tie_word_embeddings);
        assert_eq!(text.indexer.indexer_kv_heads, 1);
        let shape = text.indexer.shape(
            text.attention,
            text.rotary_dim(),
            text.rope_parameters.mrope_axes(),
            text.indexer.ring_capacity(),
        );
        assert_eq!(shape.rotary_dim, 32);
        assert_eq!(shape.mrope_axes, 3);
        assert_eq!(shape.index_kv_heads, 1);

        let mut bad_kv = text.clone();
        bad_kv.indexer.indexer_kv_heads = 2;
        assert!(bad_kv.validate().is_err());

        let mut bad_budget = text.clone();
        bad_budget.indexer.indexer_budget = 1000;
        assert!(bad_budget.validate().is_err());

        let mut bad_ple = text.clone();
        bad_ple.ple.ple_layer_ids = vec![0];
        assert!(bad_ple.validate().is_err());

        let mut dup_ple = text.clone();
        dup_ple.ple.ple_layer_ids = vec![1, 1];
        assert!(dup_ple.validate().is_err());

        let mut bad_bias = text.clone();
        bad_bias.attention_bias = true;
        assert!(bad_bias.validate().is_err());

        let mut bad_mtp_emb = text.clone();
        bad_mtp_emb.mtp_use_dedicated_embeddings = true;
        assert!(bad_mtp_emb.validate().is_err());
    }

    /// Keys in `Qwen4ExpForConditionalGeneration` `config.json` that are metadata, training
    /// hyperparameters, refused vision metadata (text-only processor), checkpoint tensor-metadata
    /// hints read directly from shards, or redundant mirrors of parsed fields.
    const NON_INFERENCE_KEYS: &[&str] = &[
        "architectures",
        "dtype",
        "image_token_id",
        "language_model_only",
        "model_type",
        "tie_word_embeddings",
        "transformers_version",
        "video_token_id",
        "vision_config",
        "vision_end_token_id",
        "vision_start_token_id",
        "text_config.attention_dropout",
        "text_config.bos_token_id",
        "text_config.full_attention_interval",
        "text_config.initializer_range",
        "text_config.make_ngram_vocab_size_divisible_by",
        "text_config.max_position_embeddings",
        "text_config.model_type",
        "text_config.mtp",
        "text_config.ngram_vocab_size_base",
        "text_config.norm_topk_prob",
        "text_config.number_of_conv_states",
        "text_config.output_router_logits",
        "text_config.pad_token_id",
        "text_config.partial_rotary_factor",
        "text_config.ple_embedding_dtype",
        "text_config.rope_parameters.mrope_interleaved",
        "text_config.rope_parameters.rope_type",
        "text_config.router_aux_loss_coef",
        "text_config.seed",
        "text_config.use_cache",
    ];

    #[test]
    fn config_json_strict_full_key_coverage() {
        let nested = &["text_config", "text_config.rope_parameters"];
        let parse = |raw: &str| {
            let cfg: Config = layers::config_audit::parse_json(raw)?;
            cfg.text_config.validate().map_err(|e| e.to_string())
        };
        const FIXTURE: &str = r#"{
            "architectures": ["Qwen4ExpForConditionalGeneration"],
            "dtype": "bfloat16",
            "image_token_id": 248056,
            "language_model_only": false,
            "model_type": "qwen4_exp",
            "tie_word_embeddings": false,
            "transformers_version": "5.16.0.dev0",
            "video_token_id": 248057,
            "vision_config": {},
            "vision_end_token_id": 248054,
            "vision_start_token_id": 248053,
            "text_config": {
                "attention_bias": false,
                "attention_dropout": 0.0,
                "bos_token_id": 248044,
                "dtype": "bfloat16",
                "eos_token_id": 248044,
                "full_attention_interval": 4,
                "hc_count": 4,
                "hc_lowrank": 320,
                "head_dim": 256,
                "heads_per_ngram": 8,
                "hidden_act": "silu",
                "hidden_size": 2560,
                "indexer_budget": 2048,
                "indexer_compress_ratio": 4,
                "indexer_head_dim": 128,
                "indexer_kv_heads": 1,
                "indexer_n_heads": 4,
                "initializer_range": 0.02,
                "layer_types": ["linear_attention", "full_attention"],
                "linear_conv_kernel_dim": 4,
                "linear_key_head_dim": 128,
                "linear_num_key_heads": 16,
                "linear_num_value_heads": 48,
                "linear_value_head_dim": 128,
                "make_ngram_vocab_size_divisible_by": 128,
                "mamba_ssm_dtype": "float32",
                "max_position_embeddings": 262144,
                "model_type": "qwen4_exp_text",
                "moe_intermediate_size": 640,
                "mtp": {"num_hidden_layers": 1},
                "mtp_num_hidden_layers": 1,
                "mtp_use_dedicated_embeddings": false,
                "ngram_size": 3,
                "ngram_vocab_size_base": 20000000,
                "norm_topk_prob": true,
                "num_attention_heads": 24,
                "num_experts": 512,
                "num_experts_per_tok": 10,
                "num_hidden_layers": 2,
                "num_key_value_heads": 2,
                "number_of_conv_states": 3,
                "output_gate_type": "sigmoid",
                "output_router_logits": false,
                "pad_token_id": null,
                "partial_rotary_factor": 0.25,
                "ple_conv_kernel_size": 4,
                "ple_embed_dim": 2560,
                "ple_layer_ids": [2],
                "rms_norm_eps": 1e-6,
                "rope_parameters": {
                    "mrope_interleaved": true,
                    "mrope_section": [11, 11, 10],
                    "partial_rotary_factor": 0.25,
                    "rope_theta": 10000000.0,
                    "rope_type": "default"
                },
                "router_aux_loss_coef": 0.001,
                "seed": 1234,
                "shared_expert_intermediate_size": 640,
                "split_ngram_parts": 128,
                "tie_word_embeddings": false,
                "use_cache": true,
                "vocab_size": 248320
            }
        }"#;
        layers::config_audit::assert_all_keys_accounted(
            "qwen4-exp-fixture",
            FIXTURE,
            nested,
            NON_INFERENCE_KEYS,
            parse,
        );
        layers::config_audit::assert_rejects_unknown_key(
            "qwen4-exp-fixture",
            FIXTURE,
            Some("text_config"),
            nested,
            NON_INFERENCE_KEYS,
            parse,
        );
        #[cfg(not(target_arch = "wasm32"))]
        layers::audit_local_models!(
            "config.json",
            |v| {
                layers::config_audit::has_architecture(v, &[crate::ARCHITECTURE])
                    && layers::config_audit::has_supported_quantization(v, &["modelopt", "mxfp4"])
            },
            nested,
            NON_INFERENCE_KEYS,
            parse,
        );
    }
}

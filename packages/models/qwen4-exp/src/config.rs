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
    pub indexer_head_dim: usize,
    pub indexer_budget: usize,
    pub indexer_compress_ratio: usize,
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

    /// Fused indexed-attention shape pairing `attention` with this indexer and ring `capacity`.
    #[must_use]
    pub const fn shape(self, attention: AttentionConfig, capacity: usize) -> IndexedShape {
        IndexedShape {
            heads: attention.num_attention_heads,
            kv_heads: attention.num_key_value_heads,
            head_dim: attention.head_dim,
            index_heads: self.indexer_n_heads,
            index_dim: self.indexer_head_dim,
            ratio: self.indexer_compress_ratio,
            budget: self.indexer_budget,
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
    /// Checks that the declared layer types match `num_hidden_layers`.
    pub fn validate(&self) -> Result<()> {
        LayerType::validate(&self.layer_types, self.num_hidden_layers)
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
    }
}

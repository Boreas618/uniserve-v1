//! The fields of `config.json` the model reads.

use std::ops::Range;

use hlse::context::AxisRange;
use hlse::mesh::{DeviceMesh, Split};
use hlse::prelude::{DType, Result};
use layers::nn::{
    AttentionConfig, GatedDeltaConfig, LinearAttentionConfig, MtpConfig, SparseMoeConfig,
};
pub use layers::nn::{LayerType, RopeParameters};
use layers::ops::axes;
use layers::quantization::Quantization;
use serde::Deserialize;

/// A Qwen3.6 checkpoint's configuration: Hugging Face's `Qwen3_5MoeConfig`, whose language
/// model's fields are under `text_config`.
#[derive(Clone, Debug, Deserialize)]
pub struct Config {
    pub text_config: TextConfig,
    /// How the checkpoint stores its projections (`quantization_config`), normalized as read.
    #[serde(default, rename = "quantization_config")]
    pub quantization: Quantization,
}

/// The language model's configuration, Hugging Face's `Qwen3_5MoeTextConfig`, composed along its
/// numerical submodules (attention, rotary, gated delta linear attention, sparse MoE, and MTP).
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

    #[serde(flatten)]
    pub attention: AttentionConfig,
    /// Whether each attention head's output is gated by a sigmoid of a projection beside its
    /// query.
    #[serde(default = "gated")]
    pub attn_output_gate: bool,
    pub rope_parameters: RopeParameters,

    #[serde(flatten)]
    pub linear: LinearAttentionConfig,
    #[serde(flatten)]
    pub moe: SparseMoeConfig,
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

fn gated() -> bool {
    true
}

impl TextConfig {
    /// Checks that the declared layer types match `num_hidden_layers`.
    pub fn validate(&self) -> Result<()> {
        LayerType::validate(&self.layer_types, self.num_hidden_layers)
    }

    /// Whether decoder layer `layer` uses full attention.
    pub fn is_full_attention(&self, layer: usize) -> bool {
        self.layer_types[layer] == LayerType::FullAttention
    }

    /// Each held decoder layer's `(index, kind, ordinal)`, where `ordinal` counts earlier layers
    /// of the same kind within `held`.
    pub fn layer_kinds(&self, held: Range<usize>) -> Vec<(usize, LayerType, usize)> {
        LayerType::indexed(&self.layer_types, held)
    }

    /// The channels of a head the rotary embedding turns.
    pub fn rotary_dim(&self) -> usize {
        self.rope_parameters.rotary_dim(self.attention.head_dim)
    }

    /// The decoder layers of `kind` among `layers`.
    pub fn layers_of(&self, layers: Range<usize>, kind: LayerType) -> usize {
        kind.count(&self.layer_types[layers])
    }

    /// The gated delta networks' shape and numerics over activations of `activations`: SiLU-gated
    /// output norms, each value head's matrix stored `[key_dim, value_dim]` for coalesced chunked
    /// prefill and tiled recurrence, in the type the checkpoint states (`mamba_ssm_dtype`), else
    /// in the activations' type.
    pub fn gated_delta(&self, activations: DType) -> GatedDeltaConfig {
        self.linear
            .gated_delta(self.rms_norm_eps, axes::KEY_VALUE, activations)
    }

    /// The key/value heads a rank the mesh `mesh` places holds of an attention layer.
    pub fn kv_heads(&self, mesh: &DeviceMesh) -> AxisRange {
        self.attention.kv_slice_or_empty(mesh.tensor)
    }

    /// The attention layers among `layers` on the rank `mesh` places, the key/value heads the
    /// rank keeps of each and their width: what the appended context of their keys and values
    /// is declared by (`layers::nn::attention_context`).
    pub fn attention_heads(
        &self,
        layers: Range<usize>,
        mesh: &DeviceMesh,
    ) -> (usize, AxisRange, usize) {
        (
            self.layers_of(layers, LayerType::FullAttention),
            self.kv_heads(mesh),
            self.attention.head_dim,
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
    fn parses_flattened_qwen36_text_config() {
        const JSON: &str = r#"{
            "text_config": {
                "hidden_size": 2048,
                "num_hidden_layers": 2,
                "layer_types": ["linear_attention", "full_attention"],
                "vocab_size": 152064,
                "max_position_embeddings": 262144,
                "rms_norm_eps": 1e-6,
                "num_attention_heads": 16,
                "num_key_value_heads": 2,
                "head_dim": 256,
                "rope_parameters": {
                    "rope_theta": 10000000.0,
                    "partial_rotary_factor": 0.25,
                    "mrope_section": [11, 11, 10]
                },
                "linear_num_key_heads": 16,
                "linear_num_value_heads": 32,
                "linear_key_head_dim": 128,
                "linear_value_head_dim": 128,
                "linear_conv_kernel_dim": 4,
                "num_experts": 256,
                "num_experts_per_tok": 8,
                "moe_intermediate_size": 512,
                "shared_expert_intermediate_size": 512,
                "mtp_num_hidden_layers": 1,
                "dtype": "bfloat16"
            }
        }"#;
        let (_, config) = hlse::base::test_objects::scope(Box::new(ConfigOnly(JSON)), || {
            hlse::checkpoint::lend_checkpoint(1, |cp| cp.config::<Config>())
        });
        let config = config.expect("valid Qwen3.6 HF config");
        let text = &config.text_config;
        text.validate().unwrap();
        assert_eq!(text.attention.num_attention_heads, 16);
        assert_eq!(text.attention.head_dim, 256);
        assert!(text.attn_output_gate);
        assert!(!text.gated_delta(DType::Bf16).sigmoid_gate);
        assert_eq!(text.gated_delta(DType::Bf16).state, DType::Bf16);
        assert_eq!(text.moe.routed.num_experts, 256);
        assert_eq!(text.moe.shared_expert_intermediate_size, 512);
        assert!(text.mtp.enabled());
        text.mtp.expect_layers("Qwen3.6", 1).unwrap();
    }
}

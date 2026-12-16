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
    #[serde(default)]
    pub attention_bias: bool,
    #[serde(default)]
    pub mtp_use_dedicated_embeddings: bool,
    #[serde(default)]
    pub hidden_act: Option<String>,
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
    /// Checks that the declared layer types match `num_hidden_layers` and that every structural
    /// and numerical boundary of the configuration is valid.
    pub fn validate(&self) -> Result<()> {
        use hlse::Error;

        LayerType::validate(&self.layer_types, self.num_hidden_layers)?;
        if self.hidden_size == 0
            || self.num_hidden_layers == 0
            || self.vocab_size == 0
            || self.max_position_embeddings == 0
        {
            return Err(Error::new(format!(
                "Qwen3.6 requires positive hidden_size ({}), num_hidden_layers ({}), vocab_size \
                 ({}), and max_position_embeddings ({})",
                self.hidden_size,
                self.num_hidden_layers,
                self.vocab_size,
                self.max_position_embeddings
            )));
        }
        if !self.rms_norm_eps.is_finite() || self.rms_norm_eps <= 0.0 {
            return Err(Error::new(format!(
                "Qwen3.6 requires finite positive rms_norm_eps, got {}",
                self.rms_norm_eps
            )));
        }
        if !self.attn_output_gate {
            return Err(Error::new("Qwen3.6 requires attn_output_gate = true"));
        }
        if self.attention_bias {
            return Err(Error::new("Qwen3.6 does not support attention_bias = true"));
        }
        if self.mtp_use_dedicated_embeddings {
            return Err(Error::new(
                "Qwen3.6 MTP shares target embeddings (mtp_use_dedicated_embeddings = true is \
                 unsupported)",
            ));
        }
        if let Some(act) = self.hidden_act.as_deref()
            && act != "silu"
        {
            return Err(Error::new(format!(
                "Qwen3.6 supports hidden_act = \"silu\", got {act:?}"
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
                "Qwen3.6 invalid attention geometry: heads={}, kv_heads={}, head_dim={}",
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
                "Qwen3.6 invalid rotary parameters: theta={}, rotary_dim={rotary_dim}, \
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
                "Qwen3.6 invalid linear attention geometry: key_heads={}, value_heads={}, \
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
                "Qwen3.6 invalid MoE geometry: experts={}, top_k={}, moe_inter={}, shared_inter={}",
                moe.routed.num_experts,
                moe.routed.num_experts_per_tok,
                moe.routed.moe_intermediate_size,
                moe.shared_expert_intermediate_size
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

        let mut ungated = text.clone();
        ungated.attn_output_gate = false;
        assert!(ungated.validate().is_err());

        let mut bad_bias = text.clone();
        bad_bias.attention_bias = true;
        assert!(bad_bias.validate().is_err());

        let mut bad_mtp_emb = text.clone();
        bad_mtp_emb.mtp_use_dedicated_embeddings = true;
        assert!(bad_mtp_emb.validate().is_err());

        let mut bad_topk = text.clone();
        bad_topk.moe.routed.num_experts_per_tok = bad_topk.moe.routed.num_experts + 1;
        assert!(bad_topk.validate().is_err());

        let mut bad_lin = text.clone();
        bad_lin.linear.linear_conv_kernel_dim = 0;
        assert!(bad_lin.validate().is_err());
    }

    /// Keys in `Qwen3_5MoeForConditionalGeneration` `config.json` that are metadata, training
    /// hyperparameters, vision-boundary token IDs (owned by `chat`), or root duplicates of
    /// `text_config` / `rope_parameters` / `vision_config` fields.
    const NON_INFERENCE_KEYS: &[&str] = &[
        "architectures",
        "dtype",
        "model_type",
        "tie_word_embeddings",
        "transformers_version",
        "vision_end_token_id",
        "vision_start_token_id",
        "vision_config.dtype",
        "vision_config.hidden_act",
        "vision_config.initializer_range",
        "vision_config.model_type",
        "text_config.attention_dropout",
        "text_config.bos_token_id",
        "text_config.eos_token_id",
        "text_config.full_attention_interval",
        "text_config.initializer_range",
        "text_config.model_type",
        "text_config.output_router_logits",
        "text_config.pad_token_id",
        "text_config.partial_rotary_factor",
        "text_config.rope_parameters.mrope_interleaved",
        "text_config.rope_parameters.rope_type",
        "text_config.router_aux_loss_coef",
        "text_config.use_cache",
    ];

    #[test]
    fn config_json_strict_full_key_coverage() {
        let nested = &[
            "text_config",
            "text_config.rope_parameters",
            "vision_config",
        ];
        let parse = |raw: &str| {
            let cfg: Config = layers::config_audit::parse_json(raw)?;
            cfg.text_config.validate().map_err(|e| e.to_string())?;
            layers::vision::VisionConfig::from_json(raw.as_bytes(), "config.json")
                .map(|_| ())
                .map_err(|e| e.to_string())
        };
        const FIXTURE: &str = r#"{
            "architectures": ["Qwen3_5MoeForConditionalGeneration"],
            "image_token_id": 248056,
            "model_type": "qwen3_5_moe",
            "tie_word_embeddings": false,
            "transformers_version": "4.57.1",
            "video_token_id": 248057,
            "vision_config": {
                "deepstack_visual_indexes": [],
                "depth": 27,
                "hidden_act": "gelu_pytorch_tanh",
                "hidden_size": 1152,
                "in_channels": 3,
                "initializer_range": 0.02,
                "intermediate_size": 4304,
                "model_type": "qwen3_5_moe",
                "num_heads": 16,
                "num_position_embeddings": 2304,
                "out_hidden_size": 2048,
                "patch_size": 16,
                "spatial_merge_size": 2,
                "temporal_patch_size": 2
            },
            "vision_end_token_id": 248054,
            "vision_start_token_id": 248053,
            "text_config": {
                "attention_bias": false,
                "attention_dropout": 0.0,
                "attn_output_gate": true,
                "bos_token_id": 248044,
                "dtype": "bfloat16",
                "eos_token_id": 248044,
                "full_attention_interval": 4,
                "head_dim": 256,
                "hidden_act": "silu",
                "hidden_size": 2048,
                "initializer_range": 0.02,
                "layer_types": ["linear_attention", "full_attention"],
                "linear_conv_kernel_dim": 4,
                "linear_key_head_dim": 128,
                "linear_num_key_heads": 16,
                "linear_num_value_heads": 32,
                "linear_value_head_dim": 128,
                "mamba_ssm_dtype": "float32",
                "max_position_embeddings": 262144,
                "model_type": "qwen3_5_moe_text",
                "moe_intermediate_size": 512,
                "mtp_num_hidden_layers": 1,
                "mtp_use_dedicated_embeddings": false,
                "num_attention_heads": 16,
                "num_experts": 256,
                "num_experts_per_tok": 8,
                "num_hidden_layers": 2,
                "num_key_value_heads": 2,
                "output_router_logits": false,
                "pad_token_id": null,
                "partial_rotary_factor": 0.25,
                "rms_norm_eps": 1e-6,
                "rope_parameters": {
                    "mrope_interleaved": true,
                    "mrope_section": [11, 11, 10],
                    "partial_rotary_factor": 0.25,
                    "rope_theta": 10000000.0,
                    "rope_type": "default"
                },
                "router_aux_loss_coef": 0.001,
                "shared_expert_intermediate_size": 512,
                "tie_word_embeddings": false,
                "use_cache": true,
                "vocab_size": 248320
            }
        }"#;
        layers::config_audit::assert_all_keys_accounted(
            "qwen36-fixture",
            FIXTURE,
            nested,
            NON_INFERENCE_KEYS,
            parse,
        );
        layers::config_audit::assert_rejects_unknown_key(
            "qwen36-fixture",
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

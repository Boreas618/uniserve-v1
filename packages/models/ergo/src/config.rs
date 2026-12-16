//! The fields of `config.json` the model reads, normalized once at the package's loading
//! boundary.

use layers::nn::{AttentionConfig, SparseMoeConfig};
use layers::quantization::{Quantization, Scheme};
use serde::{Deserialize, Deserializer};

/// Ergo's alternating sliding-window (with RoPE) and global (NoPE) attention parameters.
#[derive(Clone, Copy, Debug, Deserialize)]
pub struct ErgoAttentionConfig {
    #[serde(flatten)]
    pub heads: AttentionConfig,
    pub rope_theta: f32,
    /// Every `global_attention_every_n_layers`-th layer (1-indexed) attends every key without
    /// positions; the others attend a sliding window with rotary positions.
    pub global_attention_every_n_layers: usize,
    /// The keys a sliding-window layer's query sees, its own included.
    pub local_attention_window: usize,
    /// A global layer's attention logits are multiplied by this beside `1 / sqrt(head_dim)`:
    /// one where the checkpoint states none or `null`, as the released checkpoint does.
    #[serde(default = "unscaled", deserialize_with = "scale")]
    pub global_attention_scale: f32,
}

impl ErgoAttentionConfig {
    /// Whether layer `layer` attends a sliding window with rotary positions (three layers in
    /// four), rather than every key without positions.
    #[must_use]
    pub fn is_local(&self, layer: usize) -> bool {
        !(layer + 1).is_multiple_of(self.global_attention_every_n_layers)
    }

    /// Validates Ergo-specific attention dimensions, rotary base, window, and scaling bounds.
    pub fn check(&self) -> Result<(), String> {
        if self.heads.num_attention_heads == 0 {
            return Err("num_attention_heads must be positive".to_owned());
        }
        if self.heads.num_key_value_heads == 0 {
            return Err("num_key_value_heads must be positive".to_owned());
        }
        if !self
            .heads
            .num_attention_heads
            .is_multiple_of(self.heads.num_key_value_heads)
        {
            return Err(format!(
                "num_attention_heads ({}) must be a multiple of num_key_value_heads ({})",
                self.heads.num_attention_heads, self.heads.num_key_value_heads
            ));
        }
        if self.heads.head_dim == 0 || !self.heads.head_dim.is_multiple_of(2) {
            return Err(format!(
                "head_dim ({}) must be a positive even integer",
                self.heads.head_dim
            ));
        }
        if !self.rope_theta.is_finite() || self.rope_theta <= 0.0 {
            return Err(format!(
                "rope_theta ({}) must be finite and positive",
                self.rope_theta
            ));
        }
        if self.global_attention_every_n_layers == 0 {
            return Err("global_attention_every_n_layers must be positive".to_owned());
        }
        if self.local_attention_window == 0 {
            return Err("local_attention_window must be positive".to_owned());
        }
        if !self.global_attention_scale.is_finite() || self.global_attention_scale <= 0.0 {
            return Err(format!(
                "global_attention_scale ({}) must be finite and positive",
                self.global_attention_scale
            ));
        }
        Ok(())
    }
}

/// Ergo's dense-prefix plus sigmoid-routed MXFP4 MoE feed-forward parameters.
#[derive(Clone, Debug, Deserialize)]
pub struct ErgoMoeConfig {
    #[serde(flatten)]
    pub sparse: SparseMoeConfig,
    /// The leading layers whose feed-forward is the dense ReLU² network.
    pub num_dense_blocks: usize,
    pub first_dense_intermediate_size: usize,
    /// The routes' weights are multiplied by this after their renormalization.
    pub moe_routed_scaling_factor: f32,
    /// Each expert normalizes its output with its own RMSNorm before the routes' sum.
    #[serde(default)]
    pub moe_expert_output_rms_norm: bool,
    /// How the router scores the experts: `"sigmoid_topk"`.
    pub moe_routing_method: String,
    /// The latent projection the experts would read through; Ergo has none (`0`).
    #[serde(default)]
    pub moe_latent_size: usize,
}

impl ErgoMoeConfig {
    /// Whether layer `layer` routes its tokens over experts rather than the dense network.
    #[must_use]
    pub const fn routes(&self, layer: usize) -> bool {
        layer >= self.num_dense_blocks
    }

    /// Validates Ergo-specific MoE invariants and numerical bounds.
    pub fn check(&self) -> Result<(), String> {
        if self.moe_routing_method != "sigmoid_topk" {
            return Err(format!(
                "moe_routing_method `{}`: Ergo routes by sigmoid_topk",
                self.moe_routing_method
            ));
        }
        if !self.moe_expert_output_rms_norm {
            return Err("moe_expert_output_rms_norm = false is not an Ergo checkpoint".to_owned());
        }
        if self.moe_latent_size != 0 || self.sparse.routed.num_experts == 0 {
            return Err(
                "a latent expert projection, tied embeddings or a dense stack is not served"
                    .to_owned(),
            );
        }
        if self.sparse.routed.num_experts_per_tok == 0
            || self.sparse.routed.num_experts_per_tok > self.sparse.routed.num_experts
        {
            return Err(format!(
                "num_experts_per_tok ({}) must be in 1..={}",
                self.sparse.routed.num_experts_per_tok, self.sparse.routed.num_experts
            ));
        }
        if self.sparse.routed.moe_intermediate_size == 0 {
            return Err("moe_intermediate_size must be positive".to_owned());
        }
        if self.sparse.shared_expert_intermediate_size == 0 {
            return Err("shared_intermediate_size must be positive".to_owned());
        }
        if self.num_dense_blocks > 0 && self.first_dense_intermediate_size == 0 {
            return Err(
                "first_dense_intermediate_size must be positive when num_dense_blocks > 0"
                    .to_owned(),
            );
        }
        if !self.moe_routed_scaling_factor.is_finite() || self.moe_routed_scaling_factor <= 0.0 {
            return Err(format!(
                "moe_routed_scaling_factor ({}) must be finite and positive",
                self.moe_routed_scaling_factor
            ));
        }
        Ok(())
    }
}

/// An Ergo checkpoint's configuration (`model_type = "ergo"`), composed along its attention and
/// MoE numerical submodules.
#[derive(Clone, Debug, Deserialize)]
pub struct Config {
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub vocab_size: usize,
    pub max_position_embeddings: usize,
    pub rms_norm_eps: f32,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    #[serde(flatten)]
    pub attention: ErgoAttentionConfig,
    #[serde(flatten)]
    pub moe: ErgoMoeConfig,
    /// How the checkpoint stores its projections: `{"quant_method": "mxfp4"}`, the routed
    /// experts in MXFP4 and every other weight dense ([`Config::check`]).
    #[serde(default, rename = "quantization_config")]
    pub quantization: Quantization,
}

fn unscaled() -> f32 {
    1.0
}

/// A stated attention scale, or one for `null`.
fn scale<'de, D: Deserializer<'de>>(deserializer: D) -> Result<f32, D::Error> {
    Ok(Option::<f32>::deserialize(deserializer)?.unwrap_or_else(unscaled))
}

impl Config {
    /// Refuses a configuration the model does not compute: another routing method, experts that
    /// do not normalize their outputs, a latent expert projection, tied embeddings, a dense
    /// stack, or a quantization other than MXFP4 experts.
    ///
    /// # Errors
    ///
    /// A message naming the field.
    pub fn check(&self) -> Result<(), String> {
        if self.hidden_size == 0 {
            return Err("hidden_size must be positive".to_owned());
        }
        if self.num_hidden_layers == 0 {
            return Err("num_hidden_layers must be positive".to_owned());
        }
        if self.vocab_size == 0 {
            return Err("vocab_size must be positive".to_owned());
        }
        if self.max_position_embeddings == 0 {
            return Err("max_position_embeddings must be positive".to_owned());
        }
        if !self.rms_norm_eps.is_finite() || self.rms_norm_eps <= 0.0 {
            return Err(format!(
                "rms_norm_eps ({}) must be finite and positive",
                self.rms_norm_eps
            ));
        }
        self.attention.check()?;
        self.moe.check()?;
        if self.moe.num_dense_blocks > self.num_hidden_layers {
            return Err(format!(
                "num_dense_blocks ({}) exceeds num_hidden_layers ({})",
                self.moe.num_dense_blocks, self.num_hidden_layers
            ));
        }
        if self.tie_word_embeddings {
            return Err(
                "a latent expert projection, tied embeddings or a dense stack is not served"
                    .to_owned(),
            );
        }
        match self.quantization.declared_scheme("") {
            Scheme::Mxfp4 => Ok(()),
            other => Err(format!(
                "quantization_config {other:?}: the served checkpoint stores MXFP4 experts \
                 (`mxfp4`)"
            )),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_flattened_hf_ergo_config_and_validates_invariants() {
        let json = serde_json::json!({
            "hidden_size": 4096,
            "num_hidden_layers": 32,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "vocab_size": 128000,
            "max_position_embeddings": 131072,
            "rms_norm_eps": 1e-6,
            "rope_theta": 1000000.0,
            "global_attention_every_n_layers": 4,
            "local_attention_window": 512,
            "global_attention_scale": null,
            "num_experts": 128,
            "num_experts_per_tok": 8,
            "num_dense_blocks": 1,
            "first_dense_intermediate_size": 8192,
            "moe_intermediate_size": 1536,
            "shared_intermediate_size": 3072,
            "moe_routed_scaling_factor": 2.5,
            "moe_expert_output_rms_norm": true,
            "moe_routing_method": "sigmoid_topk",
            "quantization_config": {"quant_method": "mxfp4"}
        });
        let config: Config = serde_json::from_value(json).expect("valid Ergo HF config");
        config.check().expect("valid invariants");
        assert_eq!(config.attention.heads.num_attention_heads, 32);
        assert_eq!(config.attention.global_attention_scale, 1.0);
        assert!(config.attention.is_local(0) && !config.attention.is_local(3));
        assert!(!config.moe.routes(0) && config.moe.routes(1));
        assert_eq!(config.moe.sparse.routed.num_experts, 128);
        assert_eq!(config.moe.sparse.shared_expert_intermediate_size, 3072);
    }

    #[test]
    fn rejects_zero_non_finite_and_out_of_range_bounds() {
        let base_json = serde_json::json!({
            "hidden_size": 8192,
            "num_hidden_layers": 64,
            "num_attention_heads": 64,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "vocab_size": 262144,
            "max_position_embeddings": 1048576,
            "rms_norm_eps": 1e-12,
            "rope_theta": 1000000.0,
            "global_attention_every_n_layers": 4,
            "local_attention_window": 512,
            "global_attention_scale": null,
            "num_experts": 256,
            "num_experts_per_tok": 8,
            "num_dense_blocks": 1,
            "first_dense_intermediate_size": 32768,
            "moe_intermediate_size": 4096,
            "shared_intermediate_size": 8192,
            "moe_routed_scaling_factor": 2.8284271,
            "moe_expert_output_rms_norm": true,
            "moe_routing_method": "sigmoid_topk",
            "quantization_config": {"quant_method": "mxfp4"}
        });
        let base: Config = serde_json::from_value(base_json).expect("valid 55b config");
        base.check().expect("valid 55b config checks");

        let mut cases: Vec<(&str, Config)> = Vec::new();
        macro_rules! bad {
            ($name:expr, |$c:ident| $mutate:expr) => {{
                let mut $c = base.clone();
                $mutate;
                cases.push(($name, $c));
            }};
        }

        bad!("hidden_size=0", |c| c.hidden_size = 0);
        bad!("num_hidden_layers=0", |c| c.num_hidden_layers = 0);
        bad!("vocab_size=0", |c| c.vocab_size = 0);
        bad!("max_position_embeddings=0", |c| {
            c.max_position_embeddings = 0
        });
        bad!("rms_norm_eps=0", |c| c.rms_norm_eps = 0.0);
        bad!("rms_norm_eps=NaN", |c| c.rms_norm_eps = f32::NAN);
        bad!("num_attention_heads=0", |c| {
            c.attention.heads.num_attention_heads = 0
        });
        bad!("num_key_value_heads=0", |c| {
            c.attention.heads.num_key_value_heads = 0
        });
        bad!("heads_not_divisible", |c| {
            c.attention.heads.num_attention_heads = 10;
            c.attention.heads.num_key_value_heads = 3;
        });
        bad!("head_dim=0", |c| c.attention.heads.head_dim = 0);
        bad!("head_dim_odd", |c| c.attention.heads.head_dim = 63);
        bad!("rope_theta=0", |c| c.attention.rope_theta = 0.0);
        bad!("global_attention_every_n_layers=0", |c| {
            c.attention.global_attention_every_n_layers = 0
        });
        bad!("local_attention_window=0", |c| {
            c.attention.local_attention_window = 0
        });
        bad!("global_attention_scale=0", |c| {
            c.attention.global_attention_scale = 0.0
        });
        bad!("num_dense_blocks>layers", |c| {
            c.moe.num_dense_blocks = c.num_hidden_layers + 1
        });
        bad!("first_dense_intermediate_size=0", |c| {
            c.moe.first_dense_intermediate_size = 0
        });
        bad!("num_experts_per_tok=0", |c| {
            c.moe.sparse.routed.num_experts_per_tok = 0
        });
        bad!("num_experts_per_tok>num_experts", |c| {
            c.moe.sparse.routed.num_experts_per_tok = c.moe.sparse.routed.num_experts + 1
        });
        bad!("moe_intermediate_size=0", |c| {
            c.moe.sparse.routed.moe_intermediate_size = 0
        });
        bad!("shared_intermediate_size=0", |c| {
            c.moe.sparse.shared_expert_intermediate_size = 0
        });
        bad!("moe_routed_scaling_factor=inf", |c| {
            c.moe.moe_routed_scaling_factor = f32::INFINITY
        });

        for (label, cfg) in cases {
            assert!(
                cfg.check().is_err(),
                "expected Config::check() to reject {label}"
            );
        }
    }

    /// Keys in `ErgoForCausalLM` `config.json` that are metadata, tokenizer IDs, training
    /// load-balance hints, or checkpoint export metadata not consumed by inference.
    const NON_INFERENCE_KEYS: &[&str] = &[
        "architectures",
        "bos_token_id",
        "eos_token_id",
        "intermediate_size",
        "model_flavor",
        "model_type",
        "moe_load_balance_strategy",
        "pad_token_id",
        "source_tp_size",
        "torch_dtype",
    ];

    #[test]
    fn config_json_strict_full_key_coverage() {
        let parse = |raw: &str| {
            let cfg: Config = layers::config_audit::parse_json(raw)?;
            cfg.check()
        };
        const FIXTURE: &str = r#"{
            "architectures": ["ErgoForCausalLM"],
            "bos_token_id": 2,
            "eos_token_id": 1,
            "first_dense_intermediate_size": 32768,
            "global_attention_every_n_layers": 4,
            "global_attention_scale": null,
            "head_dim": 128,
            "hidden_size": 8192,
            "intermediate_size": 4096,
            "local_attention_window": 512,
            "max_position_embeddings": 1048576,
            "model_flavor": "55b",
            "model_type": "ergo",
            "moe_expert_output_rms_norm": true,
            "moe_intermediate_size": 4096,
            "moe_latent_size": 0,
            "moe_load_balance_strategy": "deepseek",
            "moe_routed_scaling_factor": 2.8284271247461903,
            "moe_routing_method": "sigmoid_topk",
            "num_attention_heads": 64,
            "num_dense_blocks": 1,
            "num_experts": 256,
            "num_experts_per_tok": 8,
            "num_hidden_layers": 64,
            "num_key_value_heads": 8,
            "pad_token_id": 0,
            "quantization_config": {"quant_method": "mxfp4"},
            "rms_norm_eps": 1e-12,
            "rope_theta": 1000000.0,
            "shared_intermediate_size": 8192,
            "source_tp_size": 1,
            "tie_word_embeddings": false,
            "torch_dtype": "bfloat16",
            "vocab_size": 262144
        }"#;
        layers::config_audit::assert_all_keys_accounted(
            "ergo-fixture",
            FIXTURE,
            &[],
            NON_INFERENCE_KEYS,
            parse,
        );
        layers::config_audit::assert_rejects_unknown_key(
            "ergo-fixture",
            FIXTURE,
            None,
            &[],
            NON_INFERENCE_KEYS,
            parse,
        );
        #[cfg(not(target_arch = "wasm32"))]
        layers::audit_local_models!(
            "config.json",
            |v| layers::config_audit::has_architecture(v, &[crate::ARCHITECTURE]),
            &[],
            NON_INFERENCE_KEYS,
            parse,
        );
    }
}

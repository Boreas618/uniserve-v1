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

    /// Validates Ergo-specific MoE invariants.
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
        self.moe.check()?;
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
}

//! The fields of `config.json` the model reads, normalized once at the package's loading
//! boundary.

use serde::{Deserialize, Deserializer};

/// An Ergo checkpoint's configuration (`model_type = "ergo"`), as vLLM's `ErgoConfig` and
/// Hugging Face's state it.
#[derive(Clone, Debug, Deserialize)]
pub struct Config {
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub vocab_size: usize,
    pub max_position_embeddings: usize,
    pub rms_norm_eps: f32,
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
    /// Routed experts of every layer after the dense ones.
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    /// The leading layers whose feed-forward is the dense ReLU² network.
    pub num_dense_blocks: usize,
    pub first_dense_intermediate_size: usize,
    pub moe_intermediate_size: usize,
    pub shared_intermediate_size: usize,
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
    #[serde(default)]
    pub tie_word_embeddings: bool,
    /// How the checkpoint stores its projections: `{"quant_method": "mxfp4"}`, the routed
    /// experts in MXFP4 and every other weight dense ([`Config::check`]).
    #[serde(default)]
    pub quantization_config: Option<QuantizationConfig>,
}

/// The checkpoint's `quantization_config`, of which the model reads the method alone.
#[derive(Clone, Debug, Deserialize)]
pub struct QuantizationConfig {
    pub quant_method: String,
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
        if self.moe_routing_method != "sigmoid_topk" {
            return Err(format!(
                "moe_routing_method `{}`: Ergo routes by sigmoid_topk",
                self.moe_routing_method
            ));
        }
        if !self.moe_expert_output_rms_norm {
            return Err("moe_expert_output_rms_norm = false is not an Ergo checkpoint".to_owned());
        }
        if self.moe_latent_size != 0 || self.tie_word_embeddings || self.num_experts == 0 {
            return Err(
                "a latent expert projection, tied embeddings or a dense stack is not served"
                    .to_owned(),
            );
        }
        let method = self
            .quantization_config
            .as_ref()
            .map(|stated| stated.quant_method.as_str());
        match method {
            Some("mxfp4") => Ok(()),
            other => Err(format!(
                "quantization_config.quant_method {other:?}: the served checkpoint stores MXFP4 \
                 experts (`mxfp4`)"
            )),
        }
    }

    /// Whether layer `layer` attends a sliding window with rotary positions (three layers in
    /// four), rather than every key without positions.
    pub fn is_local(&self, layer: usize) -> bool {
        !(layer + 1).is_multiple_of(self.global_attention_every_n_layers)
    }

    /// Whether layer `layer` routes its tokens over experts rather than the dense network.
    pub fn routes(&self, layer: usize) -> bool {
        layer >= self.num_dense_blocks
    }
}

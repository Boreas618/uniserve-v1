//! The fields of `config.json` the model reads.

use serde::Deserialize;

/// A Qwen3 checkpoint's configuration, as Hugging Face's `Qwen3Config` states it, with the
/// routed experts `Qwen3MoeConfig` states beside them.
#[derive(Clone, Debug, Deserialize)]
pub struct Config {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub max_position_embeddings: usize,
    pub rms_norm_eps: f32,
    /// The rotary base: `rope_theta`, or under `rope_parameters` as Transformers 5 writes it.
    #[serde(default)]
    rope_theta: Option<f32>,
    #[serde(default)]
    rope_parameters: Option<RopeParameters>,
    pub vocab_size: usize,
    #[serde(default)]
    pub tie_word_embeddings: bool,

    /// Routed experts of a layer that routes; none for a dense stack.
    #[serde(default)]
    pub num_experts: usize,
    #[serde(default)]
    pub num_experts_per_tok: usize,
    #[serde(default)]
    pub moe_intermediate_size: usize,
    /// Whether a token's top-k weights renormalize to sum to one.
    #[serde(default)]
    pub norm_topk_prob: bool,
    /// Every `decoder_sparse_step`-th layer routes, unless it is one of `mlp_only_layers`.
    #[serde(default = "every_layer")]
    pub decoder_sparse_step: usize,
    #[serde(default)]
    pub mlp_only_layers: Vec<usize>,
    /// Model compute dtype declared in `config.json` (`torch_dtype` or `dtype`, default BF16).
    #[serde(default, alias = "dtype")]
    pub torch_dtype: Option<String>,
}

fn every_layer() -> usize {
    1
}

/// The rotary embedding's parameters as Transformers 5 states them (`rope_parameters`).
#[derive(Clone, Debug, Deserialize)]
struct RopeParameters {
    rope_theta: f32,
}

impl Config {
    /// The rotary base, wherever the checkpoint states it.
    pub fn rope_theta(&self) -> Result<f32, String> {
        self.rope_theta
            .or(self.rope_parameters.as_ref().map(|rope| rope.rope_theta))
            .ok_or_else(|| "the configuration states no rope_theta".to_owned())
    }

    /// Whether decoder layer `layer` routes its tokens over experts rather than through the
    /// dense MLP (`Qwen3MoeSparseMoeBlock`'s placement).
    pub fn routes(&self, layer: usize) -> bool {
        self.num_experts > 0
            && !self.mlp_only_layers.contains(&layer)
            && (layer + 1).is_multiple_of(self.decoder_sparse_step.max(1))
    }

    /// The bytes one token's keys and values take over `layers` layers on a rank that holds
    /// `kv_heads` of the heads, in an element of `element` bytes.
    pub fn kv_bytes(&self, layers: usize, kv_heads: usize, element: usize) -> usize {
        layers * 2 * kv_heads * self.head_dim * element
    }

    /// The model's default compute element type from `config.json` (`bfloat16` when omitted).
    pub fn dtype(&self) -> uniserve::tensor::DType {
        match self.torch_dtype.as_deref() {
            Some("float16" | "f16") => uniserve::tensor::DType::F16,
            Some("float32" | "f32") => uniserve::tensor::DType::F32,
            _ => uniserve::tensor::DType::Bf16,
        }
    }
}

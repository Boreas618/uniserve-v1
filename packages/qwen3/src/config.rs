//! The fields of `config.json` the model reads.

use serde::Deserialize;

/// A Qwen3 checkpoint's configuration, as Hugging Face's `Qwen3Config` states it.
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
    pub rope_theta: f32,
    pub vocab_size: usize,
    #[serde(default)]
    pub tie_word_embeddings: bool,
}

impl Config {
    /// The bytes one token's keys and values take over every layer on a rank that holds
    /// `kv_heads` of the heads, in an element of `element` bytes.
    pub fn kv_bytes(&self, kv_heads: usize, element: usize) -> usize {
        self.num_hidden_layers * 2 * kv_heads * self.head_dim * element
    }
}

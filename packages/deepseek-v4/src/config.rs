//! The fields of `config.json` the model reads.

use serde::Deserialize;

/// A DeepSeek-V4 checkpoint's configuration (`DeepseekV4ForCausalLM`).
#[derive(Clone, Debug, Deserialize)]
pub struct Config {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub rms_norm_eps: f32,

    /// Query heads, each of `head_dim` channels; one key head serves them all, its rows the
    /// keys and the values alike.
    pub num_attention_heads: usize,
    pub head_dim: usize,
    /// The trailing channels of a head the rotary embedding turns.
    pub qk_rope_head_dim: usize,
    pub q_lora_rank: usize,
    /// The groups of heads the output projection maps through a rank of `o_lora_rank` each.
    pub o_groups: usize,
    pub o_lora_rank: usize,
    /// The tokens every query attends before it, its own included.
    pub sliding_window: usize,
    /// Each layer's compression of its keys: `0` for none, else the tokens one compressed
    /// entry pools.
    pub compress_ratios: Vec<usize>,
    /// The indexer's heads and their width, and the compressed entries it selects.
    pub index_n_heads: usize,
    pub index_head_dim: usize,
    pub index_topk: usize,

    pub rope_theta: f32,
    /// The base of the rotary embedding of a layer that compresses its keys.
    pub compress_rope_theta: f32,
    pub rope_scaling: RopeScaling,

    pub n_routed_experts: usize,
    pub n_shared_experts: usize,
    pub num_experts_per_tok: usize,
    pub moe_intermediate_size: usize,
    /// The leading layers that route each token by its id (`tid2eid`).
    pub num_hash_layers: usize,
    pub routed_scaling_factor: f32,
    /// The bound of the experts' gated activation.
    pub swiglu_limit: f32,

    /// The streams of the hyper-connections each token carries between blocks.
    pub hc_mult: usize,
    pub hc_sinkhorn_iters: usize,
    pub hc_eps: f32,
}

/// YaRN's frequency interpolation (`rope_scaling`), applied in the layers that compress.
#[derive(Clone, Debug, Deserialize)]
pub struct RopeScaling {
    pub factor: f32,
    pub original_max_position_embeddings: usize,
    pub beta_fast: f32,
    pub beta_slow: f32,
}

impl Config {
    /// The tokens one compressed entry of layer `layer` pools, `0` for a layer that does not
    /// compress.
    pub fn ratio(&self, layer: usize) -> usize {
        self.compress_ratios.get(layer).copied().unwrap_or(0)
    }

    /// YaRN's interpolation of a compressing layer's frequencies, `(factor, low, high)`: the
    /// pairs from `low` to `high` turn at a blend of the interpolated and the original
    /// frequency, linear in the pair's index (the reference's `precompute_freqs_cis`).
    pub fn yarn(&self) -> (f32, f32, f32) {
        let dim = self.qk_rope_head_dim as f32;
        let base = self.compress_rope_theta;
        let scaling = &self.rope_scaling;
        let original = scaling.original_max_position_embeddings as f32;
        let correction = |rotations: f32| {
            dim * (original / (rotations * 2.0 * std::f32::consts::PI)).ln() / (2.0 * base.ln())
        };
        let low = correction(scaling.beta_fast).floor().max(0.0);
        let high = correction(scaling.beta_slow).ceil().min(dim - 1.0);
        let high = if low == high { high + 0.001 } else { high };

        (scaling.factor, low, high)
    }
}

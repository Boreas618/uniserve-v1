//! The fields of `config.json` the model reads: the checkpoint's text configuration.

use serde::Deserialize;

/// A DeepSeek-V4.1 checkpoint's text configuration (`DeepseekV41ForCausalLM`'s `text_config`).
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
    /// The positions every query attends before it, its own included.
    pub sliding_window: usize,
    /// Each layer's compressed entries: `0` for none, else the positions one entry pools.
    pub compress_ratios: Vec<usize>,
    /// The layers that compress their keys into entries; the layers after one up to the next
    /// read its entries.
    pub kv_source_layer_ids: Vec<usize>,
    /// The layers whose indexer selects the entries; the layers after one up to the next attend
    /// its selection.
    pub index_source_layer_ids: Vec<usize>,
    /// The indexer's heads, their width and the entries it selects.
    pub index_n_heads: usize,
    pub index_head_dim: usize,
    pub index_topk: usize,
    /// The indexer's first level: the candidate-source layer and the blocks of
    /// `candidate_block_size` entries it keeps, `candidate_topk_blocks` of them.
    #[serde(default)]
    pub candidate_source_layer_id: Option<usize>,
    pub candidate_topk_blocks: usize,
    pub candidate_block_size: usize,
    /// Maximum sequence context supported by the checkpoint.
    #[serde(default)]
    pub max_position_embeddings: Option<usize>,

    pub rope_theta: f32,
    /// The base of the rotary embedding of a layer with entries.
    pub compress_rope_theta: f32,
    pub rope_scaling: RopeScaling,

    pub n_routed_experts: usize,
    pub n_shared_experts: usize,
    pub num_experts_per_tok: usize,
    pub moe_intermediate_size: usize,
    pub routed_scaling_factor: f32,
    /// The bound of the experts' gated activation.
    pub swiglu_limit: f32,

    /// The streams of the hyper-connections each token carries between blocks.
    pub hc_mult: usize,
    pub hc_sinkhorn_iters: usize,
    pub hc_eps: f32,

    /// The layers whose residual streams take an n-gram lookup, each its table's rows.
    pub engram_layer_ids: Vec<usize>,
    pub engram_num_embeddings: Vec<usize>,
    /// The longest n-gram hashed: the token and the `engram_max_ngram_size - 1` before it.
    pub engram_max_ngram_size: usize,
    pub engram_n_heads: usize,
    pub engram_head_dim: usize,
    /// The token that stands for a position before the sequence in an n-gram.
    pub engram_pad_token_id: usize,

    /// The DSpark drafter's blocks (weights under `mtp.*`): none for a checkpoint without it.
    #[serde(default)]
    pub num_nextn_predict_layers: usize,
    /// The token that fills a draft block's positions after its anchor (`[anchor, noise, noise]`).
    #[serde(default = "dspark::noise_token_id")]
    pub dspark_noise_token_id: u32,
    /// The target layers whose input streams the drafter reads.
    #[serde(default)]
    pub dspark_target_layer_ids: Vec<usize>,
    /// The rank of the drafter's Markov head.
    #[serde(default = "dspark::markov_rank")]
    pub dspark_markov_rank: usize,
    /// The routed experts of a draft block, and the routes of each token over them.
    #[serde(default = "dspark::routed_experts")]
    pub dspark_n_routed_experts: usize,
    #[serde(default = "dspark::experts_per_token")]
    pub dspark_num_experts_per_tok: usize,
}

/// The DSpark fields' values where the checkpoint states none: the released drafter's.
mod dspark {
    pub(super) fn noise_token_id() -> u32 {
        128_799
    }

    pub(super) fn markov_rank() -> usize {
        256
    }

    pub(super) fn routed_experts() -> usize {
        128
    }

    pub(super) fn experts_per_token() -> usize {
        3
    }
}

/// YaRN's frequency interpolation (`rope_scaling`), applied in the layers with entries.
#[derive(Clone, Debug, Deserialize)]
pub struct RopeScaling {
    pub factor: f32,
    pub original_max_position_embeddings: usize,
    pub beta_fast: f32,
    pub beta_slow: f32,
}

impl Config {
    /// The positions one entry of layer `layer` pools, `0` for a layer without entries.
    pub fn ratio(&self, layer: usize) -> usize {
        self.compress_ratios.get(layer).copied().unwrap_or(0)
    }

    /// The source a layer with entries reads them from: the last `sources` layer at or before
    /// it.
    pub fn source(sources: &[usize], layer: usize) -> Option<usize> {
        sources
            .iter()
            .copied()
            .filter(|source| *source <= layer)
            .max()
    }

    /// The maximum sequence context indexed by the model (`max_position_embeddings`, defaulting
    /// to 1,048,576 tokens when omitted).
    pub fn positions(&self) -> usize {
        self.max_position_embeddings.unwrap_or(1_048_576)
    }

    /// Whether the checkpoint carries a DSpark drafter (`mtp.*`).
    pub fn has_dspark(&self) -> bool {
        self.num_nextn_predict_layers > 0 && !self.dspark_target_layer_ids.is_empty()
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

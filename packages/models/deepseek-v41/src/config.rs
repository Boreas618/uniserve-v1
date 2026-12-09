//! The fields of `config.json` the model reads, where DeepSeek-V4.1-Flash publishes them: the
//! text model's configuration under `text_config` and its weights' encoding under
//! `quantization_config`. The vision tower's `vision_config` is not this package's.

use hlse::checkpoint::Checkpoint;
use hlse::{Error, Result};
use layers::nn::{HyperStreams, SinkhornConfig};
use serde::Deserialize;

/// `config.json` as the checkpoint publishes it.
#[derive(Deserialize)]
struct Published {
    text_config: Config,
    quantization_config: Quantization,
}

/// How the checkpoint encodes its weights (`quantization_config`): E4M3 projections scaled per
/// `weight_block_size` block, FP4 routed experts scaled per 32 inputs, every scale an E8M0
/// exponent. The kernels read exactly this encoding, so another value is refused when
/// `config.json` is read.
#[derive(Clone, Debug, Deserialize)]
pub struct Quantization {
    pub quant_method: QuantMethod,
    pub scale_fmt: ScaleFormat,
    /// The `[output, input]` extents of the block one projection scale covers.
    pub weight_block_size: [usize; 2],
    pub expert_dtype: ExpertDtype,
}

/// The projections' element type: E4M3.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum QuantMethod {
    Fp8,
}

/// The scales' encoding: unsigned E8M0 exponents.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ScaleFormat {
    Ue8m0,
}

/// The routed experts' element type: FP4 E2M1, two values to each stored I8.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ExpertDtype {
    Fp4,
}

/// The block of a projection's scale the kernels read.
const WEIGHT_BLOCK: [usize; 2] = [32, 32];

impl Config {
    /// The text configuration of `checkpoint`'s `config.json`, after checking that its weights
    /// are encoded as the kernels read them.
    ///
    /// # Errors
    ///
    /// No `config.json`, a field missing or of another type, or a quantization the kernels do
    /// not read.
    pub fn read(checkpoint: &Checkpoint) -> Result<Self> {
        Self::parse(&checkpoint.file("config.json")?)
    }

    /// [`Config::read`] of the bytes of a `config.json`.
    pub fn parse(bytes: &[u8]) -> Result<Self> {
        let published: Published = serde_json::from_slice(bytes)
            .map_err(|error| Error::new(format!("config.json: {error}")))?;
        let block = published.quantization_config.weight_block_size;
        if block != WEIGHT_BLOCK {
            return Err(Error::new(format!(
                "config.json: projections scaled per {block:?} block, the kernels read {WEIGHT_BLOCK:?}"
            )));
        }

        Ok(published.text_config)
    }
}

/// A DeepSeek-V4.1 checkpoint's text configuration (`DeepseekV41ForCausalLM`'s `text_config`),
/// composed along its numerical submodules.
#[derive(Clone, Debug, Deserialize)]
pub struct Config {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub rms_norm_eps: f32,
    /// Maximum sequence context supported by the checkpoint.
    pub max_position_embeddings: usize,
    #[serde(flatten)]
    pub attention: AttentionConfig,
    #[serde(flatten)]
    pub indexer: IndexerConfig,
    #[serde(flatten)]
    pub rope: RopeConfig,
    #[serde(flatten)]
    pub moe: MoeConfig,
    #[serde(flatten)]
    pub hyper: HyperConfig,
    #[serde(flatten)]
    pub engram: EngramConfig,
    #[serde(flatten)]
    pub dspark: DsparkConfig,
}

/// Attention head dimensions, sliding-window width, and compressed KV pooling layout.
#[derive(Clone, Debug, Deserialize)]
pub struct AttentionConfig {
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
}

impl AttentionConfig {
    /// The positions one entry of layer `layer` pools, `0` for a layer without entries.
    pub fn ratio(&self, layer: usize) -> usize {
        self.compress_ratios.get(layer).copied().unwrap_or(0)
    }

    /// The KV-compressing source layer that `layer` reads from: the last `kv_source_layer_ids`
    /// layer at or before it.
    pub fn kv_source(&self, layer: usize) -> Option<usize> {
        self.kv_source_layer_ids
            .iter()
            .copied()
            .filter(|source| *source <= layer)
            .max()
    }
}

/// Two-level sparse-attention indexer configuration.
#[derive(Clone, Debug, Deserialize)]
pub struct IndexerConfig {
    /// The layers whose indexer selects the entries; the layers after one up to the next attend
    /// its selection.
    pub index_source_layer_ids: Vec<usize>,
    /// The indexer's heads, their width and the entries it selects.
    pub index_n_heads: usize,
    pub index_head_dim: usize,
    pub index_topk: usize,
    /// The indexer's first level: the candidate-source layer and the blocks of
    /// `candidate_block_size` entries it keeps, `candidate_topk_blocks` of them.
    pub candidate_source_layer_id: usize,
    pub candidate_topk_blocks: usize,
    pub candidate_block_size: usize,
}

/// Rotary embedding bases and YaRN frequency-interpolation configuration.
#[derive(Clone, Debug, Deserialize)]
pub struct RopeConfig {
    pub rope_theta: f32,
    /// The base of the rotary embedding of a layer with entries.
    pub compress_rope_theta: f32,
    pub rope_scaling: RopeScaling,
}

impl RopeConfig {
    /// YaRN's interpolation of a compressing layer's frequencies, `(factor, low, high)`: the
    /// pairs from `low` to `high` turn at a blend of the interpolated and the original
    /// frequency, linear in the pair's index (the reference's `precompute_freqs_cis`).
    pub fn yarn(&self, qk_rope_head_dim: usize) -> (f32, f32, f32) {
        let dim = qk_rope_head_dim as f32;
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

/// YaRN's frequency interpolation (`rope_scaling`), applied in the layers with entries.
#[derive(Clone, Debug, Deserialize)]
pub struct RopeScaling {
    pub factor: f32,
    pub original_max_position_embeddings: usize,
    pub beta_fast: f32,
    pub beta_slow: f32,
}

/// Routed and shared MoE feed-forward configuration.
#[derive(Clone, Debug, Deserialize)]
pub struct MoeConfig {
    #[serde(flatten)]
    pub routed: layers::nn::MoeConfig,
    pub n_shared_experts: usize,
    pub routed_scaling_factor: f32,
    /// The bound of the experts' gated activation.
    pub swiglu_limit: f32,
}

/// Hyper-connection residual stream mixing configuration.
#[derive(Clone, Debug, Deserialize)]
pub struct HyperConfig {
    /// The streams of the hyper-connections each token carries between blocks.
    pub hc_mult: usize,
    pub hc_sinkhorn_iters: usize,
    pub hc_eps: f32,
}

impl HyperConfig {
    /// Builds the shared [`SinkhornConfig`] for `hidden_size` channels and `norm_eps`.
    pub fn sinkhorn(&self, hidden_size: usize, norm_eps: f32) -> SinkhornConfig {
        SinkhornConfig {
            streams: HyperStreams::new(self.hc_mult, hidden_size),
            iterations: self.hc_sinkhorn_iters,
            norm_eps,
            eps: self.hc_eps,
        }
    }
}

/// N-gram residual lookup table and hashing configuration.
#[derive(Clone, Debug, Deserialize)]
pub struct EngramConfig {
    /// The layers whose residual streams take an n-gram lookup, each its table's rows.
    pub engram_layer_ids: Vec<usize>,
    pub engram_num_embeddings: Vec<usize>,
    /// The longest n-gram hashed: the token and the `engram_max_ngram_size - 1` before it.
    pub engram_max_ngram_size: usize,
    pub engram_n_heads: usize,
    pub engram_head_dim: usize,
    /// The token that stands for a position before the sequence in an n-gram.
    pub engram_pad_token_id: usize,
    /// The bound below which each n-gram head's table modulus is the next unused prime.
    pub engram_vocab_size: usize,
    /// The ids the tokenizer's vocabulary normalizes to, which the n-gram hashes read.
    pub engram_compressed_vocab_size: usize,
}

/// DSpark 3-layer speculative drafter configuration (`mtp.*`).
#[derive(Clone, Debug, Deserialize)]
pub struct DsparkConfig {
    /// The DSpark drafter's blocks (weights under `mtp.*`).
    pub num_nextn_predict_layers: usize,
    /// The token that fills a draft block's positions after its anchor (`[anchor, noise, noise]`).
    pub dspark_noise_token_id: u32,
    /// The target layers whose input streams the drafter reads.
    pub dspark_target_layer_ids: Vec<usize>,
    /// The rank of the drafter's Markov head.
    pub dspark_markov_rank: usize,
    /// The routed experts of a draft block, and the routes of each token over them.
    pub dspark_n_routed_experts: usize,
    pub dspark_num_experts_per_tok: usize,
}

impl DsparkConfig {
    /// Whether the checkpoint carries a DSpark drafter (`mtp.*`).
    pub fn enabled(&self) -> bool {
        self.num_nextn_predict_layers > 0 && !self.dspark_target_layer_ids.is_empty()
    }
}

impl Config {
    /// The maximum sequence context indexed by the model (`max_position_embeddings`).
    pub fn positions(&self) -> usize {
        self.max_position_embeddings
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// DeepSeek-V4.1-Flash-1017's `config.json` as published.
    const PUBLISHED: &str = include_str!("../tests/fixtures/config.json");

    fn published() -> serde_json::Value {
        serde_json::from_str(PUBLISHED).unwrap()
    }

    fn parse(document: &serde_json::Value) -> Result<Config> {
        Config::parse(document.to_string().as_bytes())
    }

    #[test]
    fn reads_the_text_configuration_of_the_published_config() {
        let config = Config::parse(PUBLISHED.as_bytes()).unwrap();

        assert_eq!(config.vocab_size, 129_280);
        assert_eq!(config.num_hidden_layers, 40);
        assert_eq!(config.moe.routed.num_experts, 384);
        assert_eq!(config.moe.routed.num_experts_per_tok, 6);
        assert_eq!(config.engram.engram_layer_ids, [1, 14]);
        assert_eq!(config.engram.engram_compressed_vocab_size, 99_092);
        assert_eq!(config.dspark.num_nextn_predict_layers, 3);
        assert!(config.dspark.enabled());
        assert_eq!(config.indexer.candidate_source_layer_id, 20);
        assert_eq!(config.attention.kv_source(10), Some(8));
    }

    #[test]
    fn refuses_weights_encoded_otherwise_than_the_kernels_read() {
        let mut blocks = published();
        blocks["quantization_config"]["weight_block_size"] = serde_json::json!([128, 128]);
        assert!(parse(&blocks).is_err());

        let mut experts = published();
        experts["quantization_config"]["expert_dtype"] = serde_json::json!("fp8");
        assert!(parse(&experts).is_err());

        let mut scales = published();
        scales["quantization_config"]["scale_fmt"] = serde_json::json!("fp32");
        assert!(parse(&scales).is_err());
    }

    #[test]
    fn refuses_a_text_configuration_not_under_text_config() {
        let document = published();
        let mut flat = document["text_config"].clone();
        flat["quantization_config"] = document["quantization_config"].clone();

        assert!(parse(&flat).is_err());
    }
}

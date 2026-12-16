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
/// exponent, with dynamic activation quantization. The kernels read exactly this encoding, so
/// another value is refused when `config.json` is read.
#[derive(Clone, Debug, Deserialize)]
pub struct Quantization {
    pub quant_method: QuantMethod,
    pub activation_scheme: ActivationScheme,
    pub scale_fmt: ScaleFormat,
    /// The `[output, input]` extents of the block one projection scale covers.
    pub weight_block_size: [usize; 2],
    pub expert_dtype: ExpertDtype,
}

/// The activation quantization scheme: dynamic per-block MXFP8.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ActivationScheme {
    Dynamic,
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

/// Maximum draft block width supported by the 64-key DSpark block attention tile.
pub(crate) const MAX_DSPARK_BLOCK_SIZE: usize = 64;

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
        let config = published.text_config;
        config.validate()?;

        Ok(config)
    }

    /// Validates mathematical, architectural, and kernel-contract invariants across all parsed
    /// fields so no malformed or out-of-range configuration value is silently accepted or clamped.
    fn validate(&self) -> Result<()> {
        if self.vocab_size == 0 {
            return Err(Error::new("config.json: vocab_size must be > 0"));
        }
        if self.hidden_size == 0 || !self.hidden_size.is_multiple_of(WEIGHT_BLOCK[1]) {
            return Err(Error::new(format!(
                "config.json: hidden_size={} must be a positive multiple of {}",
                self.hidden_size, WEIGHT_BLOCK[1]
            )));
        }
        if self.num_hidden_layers == 0 {
            return Err(Error::new("config.json: num_hidden_layers must be > 0"));
        }
        if !self.rms_norm_eps.is_finite() || self.rms_norm_eps <= 0.0 {
            return Err(Error::new(format!(
                "config.json: rms_norm_eps={} must be finite and > 0",
                self.rms_norm_eps
            )));
        }
        if self.max_position_embeddings == 0 {
            return Err(Error::new(
                "config.json: max_position_embeddings must be > 0",
            ));
        }

        if self.hidden_act != "silu" {
            return Err(Error::new(format!(
                "config.json: hidden_act={:?} unsupported (expected \"silu\")",
                self.hidden_act
            )));
        }
        if self.tie_word_embeddings {
            return Err(Error::new(
                "config.json: tie_word_embeddings=true unsupported (DeepSeek-V4.1 uses separate lm_head)",
            ));
        }

        let attn = &self.attention;
        if attn.num_key_value_heads != 1 {
            return Err(Error::new(format!(
                "config.json: num_key_value_heads={} unsupported (DeepSeek-V4.1 requires 1 MQA KV head)",
                attn.num_key_value_heads
            )));
        }
        if attn.attention_bias {
            return Err(Error::new("config.json: attention_bias=true unsupported"));
        }
        if attn.num_attention_heads == 0
            || attn.o_groups == 0
            || !attn.num_attention_heads.is_multiple_of(attn.o_groups)
        {
            return Err(Error::new(format!(
                "config.json: num_attention_heads={} must be positive and divisible by o_groups={}",
                attn.num_attention_heads, attn.o_groups
            )));
        }
        if attn.head_dim == 0
            || attn.qk_rope_head_dim == 0
            || attn.qk_rope_head_dim > attn.head_dim
            || !attn.qk_rope_head_dim.is_multiple_of(2)
        {
            return Err(Error::new(format!(
                "config.json: invalid head_dim={} / qk_rope_head_dim={}",
                attn.head_dim, attn.qk_rope_head_dim
            )));
        }
        if attn.q_lora_rank == 0 || attn.o_lora_rank == 0 || attn.sliding_window == 0 {
            return Err(Error::new(
                "config.json: q_lora_rank, o_lora_rank, and sliding_window must be > 0",
            ));
        }
        if attn.compress_ratios.len() < self.num_hidden_layers {
            return Err(Error::new(format!(
                "config.json: compress_ratios len {} < num_hidden_layers {}",
                attn.compress_ratios.len(),
                self.num_hidden_layers
            )));
        }
        if let Some(&bad) = attn
            .kv_source_layer_ids
            .iter()
            .find(|&&id| id >= self.num_hidden_layers)
        {
            return Err(Error::new(format!(
                "config.json: kv_source_layer_id {bad} >= num_hidden_layers {}",
                self.num_hidden_layers
            )));
        }

        let idx = &self.indexer;
        if idx.index_n_heads == 0
            || idx.index_head_dim == 0
            || idx.index_topk == 0
            || idx.candidate_block_size == 0
            || idx.candidate_topk_blocks == 0
        {
            return Err(Error::new("config.json: indexer dimensions must be > 0"));
        }
        if idx.candidate_source_layer_id >= self.num_hidden_layers {
            return Err(Error::new(format!(
                "config.json: candidate_source_layer_id {} >= num_hidden_layers {}",
                idx.candidate_source_layer_id, self.num_hidden_layers
            )));
        }
        if let Some(&bad) = idx
            .index_source_layer_ids
            .iter()
            .find(|&&id| id >= self.num_hidden_layers)
        {
            return Err(Error::new(format!(
                "config.json: index_source_layer_id {bad} >= num_hidden_layers {}",
                self.num_hidden_layers
            )));
        }

        let rope = &self.rope;
        if rope.rope_scaling.rope_type != "yarn"
            || !rope.rope_theta.is_finite()
            || rope.rope_theta <= 0.0
            || !rope.compress_rope_theta.is_finite()
            || rope.compress_rope_theta <= 1.0
            || !rope.rope_scaling.factor.is_finite()
            || rope.rope_scaling.factor <= 0.0
            || rope.rope_scaling.original_max_position_embeddings == 0
            || !rope.rope_scaling.beta_fast.is_finite()
            || !rope.rope_scaling.beta_slow.is_finite()
            || rope.rope_scaling.beta_slow <= 0.0
            || rope.rope_scaling.beta_fast <= rope.rope_scaling.beta_slow
        {
            return Err(Error::new("config.json: invalid RoPE / YaRN parameters"));
        }

        let moe = &self.moe;
        if moe.scoring_func != "sqrtsoftplus"
            || moe.topk_method != "noaux_tc"
            || !moe.norm_topk_prob
            || moe.routed.num_experts == 0
            || moe.routed.num_experts_per_tok == 0
            || moe.routed.num_experts_per_tok > moe.routed.num_experts
            || moe.routed.moe_intermediate_size == 0
            || !moe.routed_scaling_factor.is_finite()
            || moe.routed_scaling_factor <= 0.0
            || !moe.swiglu_limit.is_finite()
            || moe.swiglu_limit <= 0.0
        {
            return Err(Error::new("config.json: invalid MoE parameters"));
        }

        let hyper = &self.hyper;
        if hyper.hc_mult == 0
            || hyper.hc_sinkhorn_iters == 0
            || !hyper.hc_eps.is_finite()
            || hyper.hc_eps <= 0.0
        {
            return Err(Error::new(
                "config.json: invalid hyper-connection parameters",
            ));
        }

        let eng = &self.engram;
        if eng.engram_layer_ids.len() != eng.engram_num_embeddings.len() {
            return Err(Error::new(
                "config.json: engram_layer_ids and engram_num_embeddings length mismatch",
            ));
        }
        if let Some(&bad) = eng
            .engram_layer_ids
            .iter()
            .find(|&&id| id >= self.num_hidden_layers)
        {
            return Err(Error::new(format!(
                "config.json: engram_layer_id {bad} >= num_hidden_layers {}",
                self.num_hidden_layers
            )));
        }
        if eng.engram_layer_ids.len() > crate::kernels::ENGRAM_MAX_LAYERS {
            return Err(Error::new(format!(
                "config.json: engram_layer_ids len {} exceeds ENGRAM_MAX_LAYERS {}",
                eng.engram_layer_ids.len(),
                crate::kernels::ENGRAM_MAX_LAYERS
            )));
        }
        if !eng.engram_layer_ids.is_empty()
            && (eng.engram_num_embeddings.contains(&0)
                || eng.engram_max_ngram_size < 2
                || eng.engram_n_heads == 0
                || eng.engram_head_dim == 0
                || eng.engram_vocab_size == 0
                || eng.engram_compressed_vocab_size == 0
                || eng.engram_pad_token_id >= self.vocab_size)
        {
            return Err(Error::new("config.json: invalid Engram parameters"));
        }

        let dsp = &self.dspark;
        if (dsp.num_nextn_predict_layers > 0) != !dsp.dspark_target_layer_ids.is_empty() {
            return Err(Error::new(
                "config.json: num_nextn_predict_layers and dspark_target_layer_ids must both be empty or both non-empty",
            ));
        }
        if dsp.enabled() {
            if !(1..=MAX_DSPARK_BLOCK_SIZE).contains(&dsp.dspark_block_size) {
                return Err(Error::new(format!(
                    "config.json: dspark_block_size={} must be in 1..={MAX_DSPARK_BLOCK_SIZE}",
                    dsp.dspark_block_size
                )));
            }
            if (dsp.dspark_noise_token_id as usize) >= self.vocab_size {
                return Err(Error::new(format!(
                    "config.json: dspark_noise_token_id={} >= vocab_size={}",
                    dsp.dspark_noise_token_id, self.vocab_size
                )));
            }
            if dsp.dspark_markov_rank == 0
                || dsp.dspark_n_routed_experts == 0
                || dsp.dspark_num_experts_per_tok == 0
                || dsp.dspark_num_experts_per_tok > dsp.dspark_n_routed_experts
            {
                return Err(Error::new(
                    "config.json: invalid DSpark Markov or expert routing parameters",
                ));
            }
            if let Some(&bad) = dsp
                .dspark_target_layer_ids
                .iter()
                .find(|&&id| id >= self.num_hidden_layers)
            {
                return Err(Error::new(format!(
                    "config.json: dspark_target_layer_id {bad} >= num_hidden_layers {}",
                    self.num_hidden_layers
                )));
            }
        }
        Ok(())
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
    pub hidden_act: String,
    pub tie_word_embeddings: bool,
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
    pub num_key_value_heads: usize,
    pub attention_bias: bool,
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
    pub rope_type: String,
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
    pub scoring_func: String,
    pub topk_method: String,
    pub norm_topk_prob: bool,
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
    /// Maximum draft tokens proposed in one DSpark block (`dspark_block_size` in `config.json`).
    pub dspark_block_size: usize,
    /// The token that fills a draft block's positions after its anchor (`[anchor, noise, ...]`).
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
        assert_eq!(config.dspark.dspark_block_size, 5);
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

    #[test]
    fn validates_dspark_block_size_bounds() {
        let mut zero = published();
        zero["text_config"]["dspark_block_size"] = serde_json::json!(0);
        assert!(parse(&zero).is_err());

        let mut too_large = published();
        too_large["text_config"]["dspark_block_size"] = serde_json::json!(65);
        assert!(parse(&too_large).is_err());

        let mut omitted = published();
        omitted["text_config"]
            .as_object_mut()
            .unwrap()
            .remove("dspark_block_size");
        assert!(parse(&omitted).is_err());

        let mut bad_noise = published();
        bad_noise["text_config"]["dspark_noise_token_id"] = serde_json::json!(129_280);
        assert!(parse(&bad_noise).is_err());

        let mut bad_experts = published();
        bad_experts["text_config"]["dspark_num_experts_per_tok"] = serde_json::json!(129);
        assert!(parse(&bad_experts).is_err());

        let mut half_dspark = published();
        half_dspark["text_config"]["dspark_target_layer_ids"] = serde_json::json!([]);
        assert!(parse(&half_dspark).is_err());

        let mut bad_groups = published();
        bad_groups["text_config"]["o_groups"] = serde_json::json!(7);
        assert!(parse(&bad_groups).is_err());

        let mut bad_hidden = published();
        bad_hidden["text_config"]["hidden_size"] = serde_json::json!(5121);
        assert!(parse(&bad_hidden).is_err());

        let mut bad_kv = published();
        bad_kv["text_config"]["num_key_value_heads"] = serde_json::json!(2);
        assert!(parse(&bad_kv).is_err());

        let mut bad_act = published();
        bad_act["text_config"]["hidden_act"] = serde_json::json!("gelu");
        assert!(parse(&bad_act).is_err());

        let mut bad_bias = published();
        bad_bias["text_config"]["attention_bias"] = serde_json::json!(true);
        assert!(parse(&bad_bias).is_err());

        let mut bad_tie = published();
        bad_tie["text_config"]["tie_word_embeddings"] = serde_json::json!(true);
        assert!(parse(&bad_tie).is_err());

        let mut bad_rope_base = published();
        bad_rope_base["text_config"]["compress_rope_theta"] = serde_json::json!(1.0);
        assert!(parse(&bad_rope_base).is_err());

        let mut bad_beta = published();
        bad_beta["text_config"]["rope_scaling"]["beta_fast"] = serde_json::json!(1.0);
        assert!(parse(&bad_beta).is_err());

        let mut bad_score = published();
        bad_score["text_config"]["scoring_func"] = serde_json::json!("softmax");
        assert!(parse(&bad_score).is_err());

        let mut bad_scheme = published();
        bad_scheme["quantization_config"]["activation_scheme"] = serde_json::json!("static");
        assert!(parse(&bad_scheme).is_err());

        let mut bad_ngram = published();
        bad_ngram["text_config"]["engram_max_ngram_size"] = serde_json::json!(1);
        assert!(parse(&bad_ngram).is_err());

        let mut too_many_engram = published();
        too_many_engram["text_config"]["engram_layer_ids"] = serde_json::json!([1, 2, 3, 4, 5]);
        too_many_engram["text_config"]["engram_num_embeddings"] =
            serde_json::json!([1000, 1000, 1000, 1000, 1000]);
        assert!(parse(&too_many_engram).is_err());
    }

    /// Keys in `DeepseekV41ForCausalLM` `config.json` that are metadata, training hyperparameters,
    /// tokenizer IDs, or unused vision tower configuration (not served by this text-only package).
    const NON_INFERENCE_KEYS: &[&str] = &[
        "architectures",
        "bos_token_id",
        "dtype",
        "eos_token_id",
        "image_token_id",
        "model_type",
        "pad_token_id",
        "transformers_version",
        "vision_config",
        "text_config.attention_dropout",
        "text_config.initializer_range",
        "text_config.model_type",
        "text_config.use_cache",
    ];

    #[test]
    fn config_json_strict_full_key_coverage() {
        let nested = &[
            "text_config",
            "text_config.rope_scaling",
            "quantization_config",
        ];
        let parse_raw = |raw: &str| {
            Config::parse(raw.as_bytes())
                .map(|_| ())
                .map_err(|e| e.to_string())
        };
        let fixture = serde_json::to_string(&published()).expect("serialize fixture");
        layers::config_audit::assert_all_keys_accounted(
            "deepseek-v41-fixture",
            &fixture,
            nested,
            NON_INFERENCE_KEYS,
            parse_raw,
        );
        layers::config_audit::assert_rejects_unknown_key(
            "deepseek-v41-fixture",
            &fixture,
            Some("text_config"),
            nested,
            NON_INFERENCE_KEYS,
            parse_raw,
        );
        #[cfg(not(target_arch = "wasm32"))]
        layers::audit_local_models!(
            "config.json",
            |v| layers::config_audit::has_architecture(v, &[crate::ARCHITECTURE]),
            nested,
            NON_INFERENCE_KEYS,
            parse_raw,
        );
    }
}

//! The fields of `config.json` the model reads.

use hlse::tensor::DType;
use layers::nn::{AttentionConfig, RopeParameters};
use layers::quantization::Quantization;
use serde::Deserialize;

/// A Qwen3 checkpoint's configuration, as Hugging Face's `Qwen3Config` states it, with the
/// routed experts `Qwen3MoeConfig` states beside them.
#[derive(Clone, Debug, Deserialize)]
pub struct Config {
    /// How the checkpoint stores its projections (`quantization_config`), normalized as read.
    #[serde(default, rename = "quantization_config")]
    pub quantization: Quantization,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    #[serde(flatten)]
    pub attention: AttentionConfig,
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
    #[serde(default)]
    pub attention_bias: bool,
    #[serde(default)]
    pub use_sliding_window: bool,
    #[serde(default)]
    pub sliding_window: Option<usize>,
    #[serde(default)]
    pub hidden_act: Option<String>,
    /// The element type the model computes in (`torch_dtype`, or `dtype`; BF16 when unstated).
    #[serde(
        rename = "torch_dtype",
        alias = "dtype",
        default = "layers::precision::unstated",
        deserialize_with = "layers::precision::dtype"
    )]
    pub dtype: DType,
}

fn every_layer() -> usize {
    1
}

impl Config {
    /// Validates every structural and numerical boundary of the configuration before model open.
    pub fn validate(&self) -> hlse::Result<()> {
        use hlse::Error;

        if self.hidden_size == 0
            || self.num_hidden_layers == 0
            || self.vocab_size == 0
            || self.max_position_embeddings == 0
        {
            return Err(Error::new(format!(
                "Qwen3 requires positive hidden_size ({}), num_hidden_layers ({}), vocab_size ({}), \
                 and max_position_embeddings ({})",
                self.hidden_size,
                self.num_hidden_layers,
                self.vocab_size,
                self.max_position_embeddings
            )));
        }
        if !self.rms_norm_eps.is_finite() || self.rms_norm_eps <= 0.0 {
            return Err(Error::new(format!(
                "Qwen3 requires finite positive rms_norm_eps, got {}",
                self.rms_norm_eps
            )));
        }
        let theta = self.rope_theta().map_err(Error::new)?;
        if !theta.is_finite() || theta <= 0.0 {
            return Err(Error::new(format!(
                "Qwen3 requires finite positive rope_theta, got {theta}"
            )));
        }
        let attn = self.attention;
        if attn.num_attention_heads == 0
            || attn.num_key_value_heads == 0
            || attn.head_dim == 0
            || !attn.head_dim.is_multiple_of(2)
            || !attn
                .num_attention_heads
                .is_multiple_of(attn.num_key_value_heads)
        {
            return Err(Error::new(format!(
                "Qwen3 invalid attention geometry: heads={}, kv_heads={}, head_dim={}",
                attn.num_attention_heads, attn.num_key_value_heads, attn.head_dim
            )));
        }
        if self.attention_bias {
            return Err(Error::new("Qwen3 does not support attention_bias = true"));
        }
        if self.use_sliding_window && self.sliding_window.is_some() {
            return Err(Error::new(format!(
                "Qwen3 does not support sliding_window attention ({:?})",
                self.sliding_window
            )));
        }
        if let Some(act) = self.hidden_act.as_deref()
            && act != "silu"
        {
            return Err(Error::new(format!(
                "Qwen3 supports hidden_act = \"silu\", got {act:?}"
            )));
        }
        if let Some(&bad) = self
            .mlp_only_layers
            .iter()
            .find(|&&layer| layer >= self.num_hidden_layers)
        {
            return Err(Error::new(format!(
                "Qwen3 mlp_only_layers entry {bad} exceeds num_hidden_layers {}",
                self.num_hidden_layers
            )));
        }
        if self.num_experts > 0 && self.decoder_sparse_step == 0 {
            return Err(Error::new(
                "Qwen3 MoE requires positive decoder_sparse_step",
            ));
        }
        let has_routed = (0..self.num_hidden_layers).any(|layer| self.routes(layer));
        let has_dense = (0..self.num_hidden_layers).any(|layer| !self.routes(layer));
        if has_routed
            && (self.num_experts_per_tok == 0
                || self.num_experts_per_tok > self.num_experts
                || self.moe_intermediate_size == 0)
        {
            return Err(Error::new(format!(
                "Qwen3 MoE requires 1 <= num_experts_per_tok ({}) <= num_experts ({}) and \
                 positive moe_intermediate_size ({})",
                self.num_experts_per_tok, self.num_experts, self.moe_intermediate_size
            )));
        }
        if has_dense && self.intermediate_size == 0 {
            return Err(Error::new(
                "Qwen3 dense decoder layers require positive intermediate_size",
            ));
        }
        Ok(())
    }

    /// The rotary base, wherever the checkpoint states it.
    pub fn rope_theta(&self) -> Result<f32, String> {
        self.rope_theta
            .or(self.rope_parameters.as_ref().map(|rope| rope.rope_theta))
            .ok_or_else(|| "the configuration states no rope_theta".to_owned())
    }

    /// Whether decoder layer `layer` routes its tokens over experts rather than through the
    /// dense MLP (`Qwen3MoeSparseMoeBlock`'s layer index).
    pub fn routes(&self, layer: usize) -> bool {
        self.num_experts > 0
            && self.decoder_sparse_step > 0
            && !self.mlp_only_layers.contains(&layer)
            && (layer + 1).is_multiple_of(self.decoder_sparse_step)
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
    fn parses_flattened_qwen3_config() {
        const JSON: &str = r#"{
            "hidden_size": 4096,
            "intermediate_size": 12288,
            "num_hidden_layers": 36,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "max_position_embeddings": 40960,
            "rms_norm_eps": 1e-6,
            "rope_theta": 1000000.0,
            "vocab_size": 151936
        }"#;
        let (_, config) = hlse::base::test_objects::scope(Box::new(ConfigOnly(JSON)), || {
            hlse::checkpoint::lend_checkpoint(1, |cp| cp.config::<Config>())
        });
        let config = config.expect("valid Qwen3 HF config");
        config.validate().unwrap();
        assert_eq!(config.attention.num_attention_heads, 32);
        assert_eq!(config.attention.num_key_value_heads, 8);
        assert_eq!(config.attention.head_dim, 128);
        assert_eq!(config.rope_theta().unwrap(), 1_000_000.0);
        assert!(!config.routes(0));

        let mut bad = config.clone();
        bad.attention_bias = true;
        assert!(bad.validate().is_err());

        let mut bad = config.clone();
        bad.use_sliding_window = true;
        bad.sliding_window = Some(4096);
        assert!(bad.validate().is_err());

        let mut bad = config.clone();
        bad.hidden_act = Some("gelu".to_owned());
        assert!(bad.validate().is_err());

        let mut bad = config.clone();
        bad.num_experts = 128;
        bad.decoder_sparse_step = 0;
        assert!(bad.validate().is_err());

        let mut bad = config.clone();
        bad.num_experts = 128;
        bad.num_experts_per_tok = 0;
        bad.moe_intermediate_size = 768;
        assert!(bad.validate().is_err());

        let mut bad = config.clone();
        bad.rms_norm_eps = 0.0;
        assert!(bad.validate().is_err());
    }

    /// Keys present in Hugging Face Qwen3 / Qwen3-MoE `config.json` that are metadata, training
    /// hyperparameters, or tokenizer defaults not consumed by inference.
    const NON_INFERENCE_KEYS: &[&str] = &[
        "architectures",
        "attention_dropout",
        "bos_token_id",
        "eos_token_id",
        "initializer_range",
        "max_window_layers",
        "model_type",
        "output_router_logits",
        "pad_token_id",
        "rope_scaling",
        "router_aux_loss_coef",
        "transformers_version",
        "use_cache",
    ];

    #[test]
    fn config_json_strict_full_key_coverage() {
        let parse = |raw: &str| {
            let cfg: Config = layers::config_audit::parse_json(raw)?;
            cfg.validate().map_err(|e| e.to_string())
        };
        const FIXTURE: &str = r#"{
            "architectures": ["Qwen3MoeForCausalLM"],
            "attention_bias": false,
            "attention_dropout": 0.0,
            "bos_token_id": 151643,
            "decoder_sparse_step": 1,
            "eos_token_id": 151645,
            "head_dim": 128,
            "hidden_act": "silu",
            "hidden_size": 2048,
            "initializer_range": 0.02,
            "intermediate_size": 6144,
            "max_position_embeddings": 40960,
            "max_window_layers": 48,
            "mlp_only_layers": [],
            "model_type": "qwen3_moe",
            "moe_intermediate_size": 768,
            "norm_topk_prob": true,
            "num_attention_heads": 32,
            "num_experts": 128,
            "num_experts_per_tok": 8,
            "num_hidden_layers": 48,
            "num_key_value_heads": 4,
            "output_router_logits": false,
            "rms_norm_eps": 1e-6,
            "rope_scaling": null,
            "rope_theta": 1000000.0,
            "router_aux_loss_coef": 0.001,
            "sliding_window": null,
            "tie_word_embeddings": false,
            "torch_dtype": "bfloat16",
            "transformers_version": "4.51.0",
            "use_cache": true,
            "use_sliding_window": false,
            "vocab_size": 151936
        }"#;
        layers::config_audit::assert_all_keys_accounted(
            "qwen3-fixture",
            FIXTURE,
            &[],
            NON_INFERENCE_KEYS,
            parse,
        );
        layers::config_audit::assert_rejects_unknown_key(
            "qwen3-fixture",
            FIXTURE,
            None,
            &[],
            NON_INFERENCE_KEYS,
            parse,
        );
        #[cfg(not(target_arch = "wasm32"))]
        layers::audit_local_models!(
            "config.json",
            |v| {
                layers::config_audit::has_architecture(
                    v,
                    &[crate::ARCHITECTURE, crate::MOE_ARCHITECTURE],
                )
            },
            &[],
            NON_INFERENCE_KEYS,
            parse,
        );
    }
}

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
            && !self.mlp_only_layers.contains(&layer)
            && (layer + 1).is_multiple_of(self.decoder_sparse_step.max(1))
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
        assert_eq!(config.attention.num_attention_heads, 32);
        assert_eq!(config.attention.num_key_value_heads, 8);
        assert_eq!(config.attention.head_dim, 128);
        assert_eq!(config.rope_theta().unwrap(), 1_000_000.0);
        assert!(!config.routes(0));
    }
}

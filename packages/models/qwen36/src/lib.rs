//! The hybrid Qwen3.6 model as a package: the language model of Hugging Face's
//! `Qwen3_5MoeForConditionalGeneration` (Qwen3.6-35B-A3B), as vLLM's `Qwen3_5MoeForCausalLM`
//! computes it.
//!
//! ```text
//! hidden = embed_tokens(ids);  hidden[image tokens] = the images' rows   (a prefill's)
//! layer i:  x, residual = input_layernorm(hidden, residual)    zero-centred; the first alone
//!           hidden = self_attn(x)       gated attention over the appended keys and values
//!                 or linear_attn(x)     a gated delta network over the overwritten state
//!           x, residual = post_attention_layernorm(hidden, residual)
//!           hidden = mlp(x)             top-8 of 256 routed experts, and a gated shared one
//! x = norm(hidden, residual)
//! logits = lm_head(x[last tokens]);  tokens = sample(logits)
//! ```
//!
//! Three layers of every four mix with a gated delta network, the fourth with gated attention
//! whose rotary embedding turns a quarter of each head, by interleaved M-RoPE over each token's
//! time, row and column. A request keeps three contexts: the attention layers' keys and values,
//! a position a token, never changed once written; the gated delta layers' state, a fixed size,
//! overwritten by every step; and its images' rows, which the Qwen3-VL vision tower encodes
//! (`encode`), a position an image token, keyed by the image alone (`qwen3_vl`).

pub mod attention;
pub mod config;
mod model;
pub mod moe;
pub mod mtp;
mod processor;

pub use config::{Config, LayerType, TextConfig};
pub use model::{DecoderLayer, Qwen36, Qwen36State};
pub use mtp::Mtp;
pub use processor::Qwen36Processor;

use uniserve::register;

/// The architecture the checkpoint's `config.json` names.
pub const ARCHITECTURE: &str = "Qwen3_5MoeForConditionalGeneration";

/// Registers the model and its processors for checkpoints of [`ARCHITECTURE`].
pub fn register() {
    register::model::<Qwen36>(ARCHITECTURE);
    register::processor::<Qwen36Processor>(ARCHITECTURE);
    register::image_processor::<qwen3_vl::ImageRules>(ARCHITECTURE);
}

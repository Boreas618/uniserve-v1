//! The hybrid Qwen3.6 model as a package: the language model of Hugging Face's
//! `Qwen3_5MoeForConditionalGeneration` (Qwen3.6-35B-A3B), as vLLM's `Qwen3_5MoeForCausalLM`
//! computes it.
//!
//! ```text
//! hidden = embed_tokens(ids)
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
//! whose rotary embedding turns a quarter of each head. A request keeps two contexts: the
//! attention layers' keys and values, a position a token, never changed once written; and the
//! gated delta layers' state, a fixed size, overwritten by every step.

pub mod attention;
pub mod config;
pub mod gated_delta;
mod model;
pub mod moe;

pub use config::{Config, LayerType, TextConfig};
pub use model::{DecoderLayer, Qwen36, Qwen36State};

use uniserve::register;

/// The architecture the checkpoint's `config.json` names.
pub const ARCHITECTURE: &str = "Qwen3_5MoeForConditionalGeneration";

/// Registers the model for checkpoints of [`ARCHITECTURE`].
pub fn register() {
    register::model::<Qwen36>(ARCHITECTURE);
}

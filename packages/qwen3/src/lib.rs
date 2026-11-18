//! The dense Qwen3 model as a package: Hugging Face's `Qwen3ForCausalLM`, as vLLM's
//! `Qwen3ForCausalLM` computes it.
//!
//! ```text
//! hidden = embed_tokens(ids)
//! layer i:  x, residual = input_layernorm(hidden, residual)    the first layer normalizes alone
//!           hidden = self_attn(x)        q, k, v projections; q/k RMS norms fused into the rotation
//!           x, residual = post_attention_layernorm(hidden, residual)
//!           hidden = mlp(x)              down(silu(gate(x)) · up(x))
//! x = norm(hidden, residual)
//! logits = lm_head(x[last tokens]);  tokens = sample(logits)
//! ```
//!
//! A request keeps one context: every layer's keys and values, a position a token, never
//! changed once written.

mod config;
mod model;

pub use config::Config;
pub use model::{Qwen3, Qwen3State};

use uniserve::register;

/// The architecture the checkpoint's `config.json` names.
pub const ARCHITECTURE: &str = "Qwen3ForCausalLM";

/// Registers the model for checkpoints of [`ARCHITECTURE`].
pub fn register() {
    register::model::<Qwen3>(ARCHITECTURE);
}

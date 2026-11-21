//! The Qwen3 model as a package: Hugging Face's `Qwen3ForCausalLM` and `Qwen3MoeForCausalLM`,
//! as vLLM's `Qwen3ForCausalLM` and `Qwen3MoeForCausalLM` compute them.
//!
//! ```text
//! hidden = embed_tokens(ids)
//! layer i:  x, residual = input_layernorm(hidden, residual)    the first layer normalizes alone
//!           hidden = self_attn(x)        q, k, v projections; q/k RMS norms fused into the rotation
//!           x, residual = post_attention_layernorm(hidden, residual)
//!           hidden = mlp(x)              down(silu(gate(x)) · up(x)), or a routing layer's
//!                                        Σ_top-k weight · expert(x) over its routed experts
//! x = norm(hidden, residual)
//! logits = lm_head(x[last tokens]);  tokens = sample(logits)
//! ```
//!
//! A request keeps one context: every layer's keys and values, a position a token, never
//! changed once written.

mod config;
mod model;
mod processor;

pub use config::Config;
pub use model::{Qwen3, Qwen3State};

pub use processor::Qwen3Processor;

use uniserve::register;

/// The architecture the checkpoint's `config.json` names: the dense Qwen3.
pub const ARCHITECTURE: &str = "Qwen3ForCausalLM";

/// The architecture of Qwen3 with routed experts, which the same model serves.
pub const MOE_ARCHITECTURE: &str = "Qwen3MoeForCausalLM";

/// Registers the model and its processor for checkpoints of [`ARCHITECTURE`] and
/// [`MOE_ARCHITECTURE`].
pub fn register() {
    for architecture in [ARCHITECTURE, MOE_ARCHITECTURE] {
        register::model::<Qwen3>(architecture);
        register::processor::<Qwen3Processor>(architecture);
    }
}

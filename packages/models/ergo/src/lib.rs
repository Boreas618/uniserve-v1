//! Amazon Ergo as a package: Hugging Face's `ErgoForCausalLM`, as vLLM's Ergo model computes it.
//!
//! ```text
//! residual = tok_embeddings(ids)                       FP32
//! x        = bf16(rmsnorm(residual) · attention_norm₀)
//! layer i:  a        = attention(x)                    fused QKV; per-head QK norms; adjacent-pair
//!                                                      RoPE over a 512-key window on three layers
//!                                                      in four, no positions on the fourth
//!           residual = σ(s) · rmsnorm(a) · post_attention_norm + √(1 − σ(s)²) · residual
//!           x        = bf16(rmsnorm(residual) · ffn_norm)
//!           f        = relu(up(x))² · down              the first layer
//!                    = Σ_top-8 w · bf16(rmsnorm(expert(x)) · expert_norm) + bf16(rmsnorm(shared(x))
//!                      · shared_norm)                   every later layer: sigmoid routing,
//!                                                       MXFP4 ReLU² experts
//!           residual = σ(s) · rmsnorm(f) · post_ffn_norm + √(1 − σ(s)²) · residual
//!           x        = bf16(rmsnorm(residual) · next norm)
//! logits = fp32(x · outputᵀ)
//! ```
//!
//! A request keeps two contexts: the sliding-window layers' keys and values over the last
//! positions of their window, and the global layers' over every position.

mod config;
mod encoding;
mod model;
mod processor;

pub use config::Config;
pub use model::{Ergo, ErgoState};
pub use processor::ErgoProcessor;

use evoserve::register;

/// The architecture the checkpoint's `config.json` names.
pub const ARCHITECTURE: &str = "ErgoForCausalLM";

/// Registers the model and its processor for checkpoints of [`ARCHITECTURE`].
pub fn register() {
    register::model::<Ergo>(ARCHITECTURE);
    register::processor::<ErgoProcessor>(ARCHITECTURE);
}

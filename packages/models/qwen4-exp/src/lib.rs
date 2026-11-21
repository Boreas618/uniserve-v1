//! Qwen3.8 Flash Next as a package: the language model of `Qwen4ExpForConditionalGeneration`, as
//! vLLM's `Qwen4ExpForCausalLM` computes it.
//!
//! ```text
//! embedding:  x = embed_tokens(ids)                                   [tokens, H]
//! streams:    S = [x | x | … ]                                        [tokens, C · H]
//! layer i:    S ← S + ple(S, n-gram context)          the layers that hold a PLE layer
//!             S, x, r ← attn_hyper_connection(S, pending)             fold, norm, mix
//!             y ← linear_attn(x)  or  self_attn(x)    a gated delta network or indexed attention
//!             S, x, r ← mlp_hyper_connection(S, (y, r))
//!             y ← Σ_routes weight · expert(x) + sigmoid(g · x) · shared_expert(x)
//! read-out:   S ← combine(S, y, r)
//! logits:     lm_head(mix(norm(S[last tokens])));  tokens = sample(logits)
//! ```
//!
//! Three layers of every four mix with a gated delta network, the fourth with gated attention
//! over the tokens an indexer selects. A request keeps four contexts: the attention layers' keys,
//! values and index keys, a position a token, never changed once written; and three states of a
//! fixed size, overwritten by every step: the gated delta layers' windows and matrices, the PLE
//! layers' convolution windows, and the indexers' rings of recent raw index keys.

pub mod attention;
pub mod config;
pub mod hyper;
mod model;
mod processor;
pub mod ngram;
pub mod step;

pub use config::{Config, LayerType, TextConfig};
pub use model::{DecoderLayer, Qwen4Exp, Qwen4ExpState};
pub use processor::Qwen4ExpProcessor;

use uniserve::register;

/// The architecture the checkpoint's `config.json` names.
pub const ARCHITECTURE: &str = "Qwen4ExpForConditionalGeneration";

/// Registers the model and its processors for checkpoints of [`ARCHITECTURE`].
pub fn register() {
    register::model::<Qwen4Exp>(ARCHITECTURE);
    register::processor::<Qwen4ExpProcessor>(ARCHITECTURE);
    register::image_processor::<qwen3_vl::ImageRules>(ARCHITECTURE);
}

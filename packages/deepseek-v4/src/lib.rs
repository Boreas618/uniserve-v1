//! DeepSeek-V4 as a package: `DeepseekV4ForCausalLM` (DeepSeek-V4-Flash), as the checkpoint's
//! own inference code (`inference/model.py`) computes it.
//!
//! ```text
//! h = embed(ids) repeated over hc streams                    hyper-connections
//! block i:  x, post, comb = hc_pre(h);  f = attn(attn_norm(x));  h = hc_post(f, h, post, comb)
//!           x, post, comb = hc_pre(h);  f = ffn(ffn_norm(x));    h = hc_post(f, h, post, comb)
//! logits = head(norm(hc_head(h[last tokens])));  tokens = sample(logits)
//! ```
//!
//! Attention is one key head of 512 channels whose rows are the keys and the values, over a
//! sliding window of the last tokens and, in the layers that compress, the entries a learned
//! pooling of every `ratio` tokens wrote; a learned sink joins each softmax. Each block's
//! feed-forward part is 256 routed experts in FP4, top 6 by `sqrt(softplus)` scores or, in the
//! leading layers, by the token's id, and one shared expert. A request keeps every layer's
//! attention state in one overwritten context (`attention`), and the base's paged keys of one
//! marking call in an appended one (`model`).

pub mod attention;
pub mod config;
pub mod hyper;
pub mod kernels;
pub mod linear;
mod model;
pub mod moe;
pub mod processor;

pub use config::Config;
pub use model::{DeepseekV4, DeepseekV4State};

use uniserve::register;

/// The architecture the checkpoint's `config.json` names.
pub const ARCHITECTURE: &str = "DeepseekV4ForCausalLM";

/// Registers the model, its operators' kernels and its chat processor for checkpoints of
/// [`ARCHITECTURE`].
pub fn register() {
    register_for(ARCHITECTURE);
}

/// Registers the model, its operators' kernels and its chat processor for checkpoints whose
/// `config.json` names `architecture`: a DeepSeek-V4 checkpoint presented under another class.
pub fn register_for(architecture: &str) {
    kernels::register();
    register::model::<DeepseekV4>(architecture);
    register::processor(architecture, processor::Encoding);
}

//! DeepSeek-V4.1 as a package: `DeepseekV41ForCausalLM` (DeepSeek-V4.1-Flash), its text model
//! as the checkpoint's own inference code (`inference/model.py`) computes it.
//!
//! ```text
//! h = embed(ids) repeated over hc streams                         hyper-connections
//! block i:  h = engram(h)                                         layers with an engram
//!           s = mix(h);  f = attn(attn_norm(Σ pre·h));  h = post(f, h, s)
//!           t = mix(h);  f = ffn(ffn_norm(Σ s.pre·h));  h = post(f, h, t);  pre = t.pre
//! logits = head(norm(Σ pre·h[last tokens]));  tokens = sample(logits)
//! ```
//!
//! Attention is one key head of 512 channels whose rows are the keys and the values, over a
//! sliding window of the last positions and the compressed entries an indexer selects, which a
//! few source layers write and the layers after them share; a learned sink joins each softmax.
//! Each block's feed-forward part is 384 routed experts in FP4, top 6 by `sqrt(softplus)`
//! scores, and one shared expert; two blocks first add an n-gram lookup to their streams. A
//! request keeps every layer's attention state in the base's paged appended context (`model`,
//! `attention`), one row per position, so prefix sharing and the host tier apply automatically.
//! The vision tower and the DSpark drafter of the checkpoint are not part of the text model.

pub mod attention;
pub mod config;
pub mod engram;
pub mod hyper;
pub mod kernels;
pub mod linear;
mod model;
pub mod moe;
pub mod processor;

pub use config::Config;
pub use model::{DeepseekV41, DeepseekV41State};

use uniserve::register;

/// The architecture the checkpoint's `config.json` names.
pub const ARCHITECTURE: &str = "DeepseekV41ForCausalLM";

/// Registers the model, its operators' kernels and its chat processor for checkpoints of
/// [`ARCHITECTURE`].
pub fn register() {
    register_for(ARCHITECTURE);
}

/// Registers the model, its operators' kernels and its chat processor for checkpoints whose
/// `config.json` names `architecture`: a DeepSeek-V4.1 checkpoint presented under another class.
pub fn register_for(architecture: &str) {
    kernels::register();
    register::model::<DeepseekV41>(architecture);
    register::processor(architecture, processor::Encoding);
}

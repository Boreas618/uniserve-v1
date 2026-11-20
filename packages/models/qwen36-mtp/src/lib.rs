//! Speculative decoding for Qwen3.6: the model composed with the checkpoint's
//! multi-token-prediction module (`mtp.*`, Qwen3-Next's `Qwen3NextMultiTokenPredictor`) into one
//! model with a `verify` and a `draft` function.
//!
//! A draft entry at position `i` reads the target's final hidden state `h` there and the
//! embedding `e` of the token at `i + 1`:
//!
//! ```text
//! x    = fc([pre_fc_norm_embedding(e) | pre_fc_norm_hidden(h)])    [2·hidden] → [hidden]
//! x, r = layer(x)        a gated-attention decoder layer over the drafter's keys and values, routed
//! h'   = norm(x + r)     the drafter's hidden state at `i`, which the target's head projects
//! ```
//!
//! The embedding and the head are the target's. A verification is the target's forward over
//! each request's certain token and its drafts; it keeps the target's last hidden states for the
//! draft that follows. The speculating runner chooses every verified position's token through
//! the forward's `sample`, and judges which drafts stand by the rejection rule.

mod mtp;

pub use mtp::{Mtp, MtpState, Qwen36Mtp};

use uniserve::register;

/// Registers Qwen3.6 with speculative decoding: the composed model covers the one `qwen36`
/// registers for the same architecture.
pub fn register() {
    qwen36::register();
    register::model::<Qwen36Mtp>(qwen36::ARCHITECTURE);
}

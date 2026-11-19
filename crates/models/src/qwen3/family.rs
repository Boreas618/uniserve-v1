//! The Qwen text families as execution resolves them and request processing serves them
//! ([`nn::family`]): each a request side of [`processing::qwen`] whose causal language model is
//! the model package registered for the checkpoint's architecture (`packages/qwen3`,
//! `packages/qwen36`, `packages/qwen36-mtp`, `packages/qwen4-exp`, built into the base).
//!
//! - [`FAMILY`]: `Qwen3ForCausalLM` and `Qwen3MoeForCausalLM`, whose outputs delimit reasoning
//!   between `<think>` and `</think>` and write tool calls as JSON between `<tool_call>` and
//!   `</tool_call>`;
//! - [`HYBRID_FAMILY`]: `Qwen3_5MoeForConditionalGeneration` (Qwen3.6-35B-A3B), which reasons
//!   the same way and takes images; its tool calls are `<function=…>` and `<parameter=…>` tags
//!   between `<tool_call>` and `</tool_call>`;
//! - [`QWEN4_EXP_FAMILY`]: `Qwen4ExpForConditionalGeneration` (Qwen3.8 Flash Next), which reasons
//!   and calls tools as the hybrid family does and takes images through the Qwen-VL processor.

use nn::family::{Family, Model};

/// The `Qwen3ForCausalLM` and `Qwen3MoeForCausalLM` registration.
pub const FAMILY: Family = Family {
    request: processing::qwen::QWEN3,
    model: Model::Text,
};

/// The `Qwen3_5MoeForConditionalGeneration` registration.
pub const HYBRID_FAMILY: Family = Family {
    request: processing::qwen::QWEN3_5_MOE,
    model: Model::Text,
};

/// The `Qwen4ExpForConditionalGeneration` registration.
pub const QWEN4_EXP_FAMILY: Family = Family {
    request: processing::qwen::QWEN4_EXP,
    model: Model::Text,
};

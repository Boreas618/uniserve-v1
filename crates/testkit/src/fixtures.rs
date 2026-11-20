//! Tiny fixture checkpoints for engine and integration tests.
//!
//! Each directory holds a family's checkpoint at its smallest: a configuration and a seeded random
//! safetensors shard in FP32 and its BF16 rounding.

use std::path::{Path, PathBuf};

/// The directory of the Qwen3 test fixtures.
fn qwen3() -> &'static Path {
    Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/data/qwen3"))
}

/// The tiny Qwen3-MoE checkpoint (`Qwen3MoeForCausalLM`) in FP32.
pub fn qwen3_moe() -> PathBuf {
    qwen3().join("qwen3_moe/model")
}

/// [`qwen3_moe`] rounded to BF16.
pub fn qwen3_moe_bf16() -> PathBuf {
    qwen3().join("qwen3_moe/bf16")
}

/// The tiny Qwen3.5-MoE checkpoint (`Qwen3_5MoeForConditionalGeneration`) in FP32.
pub fn qwen3_5_moe() -> PathBuf {
    qwen3().join("qwen3_5_moe/model")
}

/// [`qwen3_5_moe`] rounded to BF16.
pub fn qwen3_5_moe_bf16() -> PathBuf {
    qwen3().join("qwen3_5_moe/bf16")
}

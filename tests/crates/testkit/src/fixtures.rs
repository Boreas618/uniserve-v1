//! Tiny fixture checkpoints for engine and integration tests.
//!
//! Each directory holds a family's checkpoint at its smallest: a configuration and a seeded random
//! safetensors shard in FP32 and its BF16 rounding.

use std::path::{Path, PathBuf};

/// The directory of the Qwen3 test fixtures.
fn qwen3() -> &'static Path {
    Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/data/qwen3"))
}

/// The tiny Qwen3-MoE checkpoint (`Qwen3MoeForCausalLM`) rounded to BF16, which the engine
/// serves: the `bf16/` beside the FP32 `model/` that `data/qwen3/generate_qwen3_moe.py` writes.
pub fn qwen3_moe_bf16() -> PathBuf {
    qwen3().join("qwen3_moe/bf16")
}

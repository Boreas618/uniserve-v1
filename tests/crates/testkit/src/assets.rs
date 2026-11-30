//! Released checkpoints the engine's tests read, identified by Hugging Face repository.
//!
//! Each release resolves from `EVOSERVE_MODELS_DIR` or through the standard Hugging Face cache
//! ([`Release::snapshot`]). Tests that read one are ignored by default: the repository holds
//! none of them.

pub use nn_testing::Release;

/// The FastH3 export of four denoising steps with sparse video attention.
pub const FAST_H3_4_STEP: Release =
    Release::new("FastVideo/FastVideo-FastH3-4-step-Preview-v1-VSA-DataFree");

/// The FastH3 export of eight denoising steps.
pub const FAST_H3_8_STEP: Release = Release::new("FastVideo/FastVideo-FastH3-8-Step-V2");

/// Amazon Ergo, a mixture-of-experts text model whose chat turns are framed by control pieces.
pub const ERGO: Release = Release::new("Amazon-FMR/Ergo");

/// The base MiniMax-H3 release, whose dense denoiser any Ulysses degree splits.
pub const MINIMAX_H3: Release = Release::new("MiniMaxAI/MiniMax-H3");

/// Qwen3-32B, a dense text model.
pub const QWEN3_32B: Release = Release::new("Qwen/Qwen3-32B");

/// Qwen3-30B-A3B, a text mixture-of-experts model.
pub const QWEN3_30B_A3B: Release = Release::new("Qwen/Qwen3-30B-A3B");

/// Qwen3-30B-A3B exported in NVFP4 by NVIDIA.
pub const QWEN3_30B_A3B_NVFP4: Release = Release::new("nvidia/Qwen3-30B-A3B-NVFP4");

/// Qwen3.6-35B-A3B, a hybrid mixture-of-experts model with a vision tower.
pub const QWEN3_6_35B_A3B: Release = Release::new("Qwen/Qwen3.6-35B-A3B");

/// Qwen3.6-35B-A3B exported in mixed FP8 / weight-only NVFP4 precision.
pub const QWEN3_6_35B_A3B_NVFP4: Release = Release::new("nvidia/Qwen3.6-35B-A3B-NVFP4");

/// Qwen3.8 Flash Next exported by RadixArk with NVFP4 experts.
pub const QWEN3_8_FLASH_NEXT_NVFP4: Release = Release::new("RadixArk/Qwen3.8-Flash-Next-NVFP4");

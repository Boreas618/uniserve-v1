//! The released checkpoints the profile runs read, each a Hugging Face repository at the commit
//! the runs were checked against ([`nn_testing::Release`]).
//!
//! A profile run reads a release's shard headers and configuration, so its kernel keys and peaks
//! are those of exactly this commit. The runs are ignored by default; with `--ignored` each
//! resolves its releases through the Hugging Face cache and fails, naming the repository and
//! the commit, when one cannot be resolved.

use nn_testing::Release;

/// The MiniMax-H3 base release: the diffusers pipeline of both networks, the text encoder and
/// the VAEs.
pub(crate) const MINIMAX_H3: Release = Release {
    repository: "MiniMaxAI/MiniMax-H3",
    revision: "42ed227ee7df40d41602854ae760620d6eb651fe",
};

/// The eight-step FastH3 student: a DMD ladder under video sparse attention.
pub(crate) const FASTH3_8_STEP: Release = Release {
    repository: "FastVideo/FastVideo-FastH3-8-Step-V2",
    revision: "3da2ddfe1954d9cda4c05b643dc0f26007a655c5",
};

/// The four-step FastH3 student: a DMD ladder under video sparse attention.
pub(crate) const FASTH3_4_STEP: Release = Release {
    repository: "FastVideo/FastVideo-FastH3-4-step-Preview-v1-VSA-DataFree",
    revision: "5ea076f35b84da4c3c82217112fa733d8eea2ae1",
};

/// The four-step student's ModelOpt NVFP4 export, whose manifest calibrates the denoiser's
/// feed-forward projections and the video decoder's block projections.
pub(crate) const FASTH3_4_STEP_NVFP4: Release = Release {
    repository: "FastVideo/FastVideo-FastH3-4-step-Preview-v1-VSA-DataFree-NVFP4",
    revision: "3e7ccea5cb400e802cdb8aa1848707a6b0c82b06",
};

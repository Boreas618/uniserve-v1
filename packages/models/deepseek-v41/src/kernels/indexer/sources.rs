//! Shared Blackwell `sm_100a` CUDA kernel sources for the two-level sparse indexer.

use evoserve::compute::Source;

/// Blackwell `sm_100a` CUDA C++ 128K radix top-k kernels (`Source::Cuda`).
pub(super) const RADIX_TOPK_CUDA: Source = Source::Cuda {
    files: &[
        evoserve::kernel_file!("radix_topk.cu", "radix_topk.cu"),
        evoserve::kernel_file!("radix_topk_build.py", "radix_topk_build.py"),
    ],
    module: "radix_topk_build",
};

/// Self-authored Blackwell `sm_100a` CUDA C++ / `tcgen05` MXFP4 Indexer cubins.
pub(super) const INDEX_SCORE_SM100: Source = Source::Cuda {
    files: &[
        evoserve::kernel_file!("index_score_sm100_build.py", "index_score_sm100_build.py"),
        evoserve::kernel_file!("index_score_sm100.cu", "index_score_sm100.cu"),
    ],
    module: "index_score_sm100_build",
};

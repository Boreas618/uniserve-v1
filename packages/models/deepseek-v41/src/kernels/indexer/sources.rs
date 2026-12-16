//! Shared Blackwell `sm_100a` CUDA kernel sources for the two-level sparse indexer.

use hlse::compute::Source;

/// Blackwell `sm_100a` CUDA C++ 128K radix top-k kernels (`Source::Cuda`).
pub(super) const RADIX_TOPK_CUDA: Source = Source::Cuda {
    files: &[
        hlse::kernel_file!("radix_topk.cu", "radix_topk.cu"),
        hlse::kernel_file!("radix_topk_build.py", "radix_topk_build.py"),
    ],
    module: "radix_topk_build",
};

/// Self-authored Blackwell `sm_100a` CUDA C++ / `tcgen05` MXFP4 Indexer cubins.
pub(super) const INDEX_SCORE_SM100: Source = Source::Cuda {
    files: &[
        hlse::kernel_file!("index_score_sm100_build.py", "index_score_sm100_build.py"),
        hlse::kernel_file!("index_score_sm100.cu", "index_score_sm100.cu"),
    ],
    module: "index_score_sm100_build",
};

/// Blackwell `sm_100a` DeepGEMM SM100 Paged/Candidate MQA Logits (`kind::mxf4`) + DeepSelect BF16
/// TopK native library (`Source::Cuda`).
pub(super) const DEEPGEMM_INDEXER_SM100: Source = Source::Cuda {
    files: &[
        hlse::kernel_file!(
            "deepgemm_indexer_sm100_build.py",
            "deepgemm_indexer_sm100_build.py"
        ),
        hlse::kernel_file!(
            "deepgemm_mqa_logits_sm100.cu",
            "deepgemm_mqa_logits_sm100.cu"
        ),
        hlse::kernel_file!("deepselect_topk_sm100.cu", "deepselect_topk_sm100.cu"),
    ],
    module: "deepgemm_indexer_sm100_build",
};

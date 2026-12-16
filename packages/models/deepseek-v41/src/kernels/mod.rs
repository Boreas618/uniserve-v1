//! The operators DeepSeek-V4.1 computes beyond the base's, organized by domain submodule:
//! - [`linear`]: quantization, block-scaled MXFP8 and BF16 linear projections, bounded SwiGLU;
//! - [`moe`]: routing, route alignment, packed FP4/FP8 routed experts, shared expert combine;
//! - [`hyper`]: Sinkhorn hyper-connection stream spread, reduce, post, expand, fused norm-quant;
//! - [`rope`]: rotary head transforms and fused Q/KV normalization + commit;
//! - [`kv`]: compact 16-plane context descriptors (`SourceRows`, `Place`), commit, compression;
//! - [`indexer`]: two-level sparse indexer scoring and exact radix / block-max top-k;
//! - [`attention`]: sliding-window + sparse compressed NVFP4/MXFP8 attention;
//! - [`engram`]: n-gram hashing, lookup, and signed-sqrt stream gating;
//! - [`dspark`]: DSpark 3-layer speculative drafting and distributed local-top-1 argmax.
//!
//! Each submodule declares its operators and kernels and registers them via [`register`].

use hlse::compute::{self, Arg, Constant, File, Grid, Source, Value};
use hlse::tensor::{DType, Tensor};
use hlse::{Error, Result};

/// Declares an operator of named fields, in the order its kernel reads them: `read`
/// (`&Tensor`), `bound` (`&Tensor` that may be [`Tensor::unbound`] for an operand the call does
/// not have), `write` (`&mut Tensor`), `float` (`f32`) and `integer` (`usize`).
macro_rules! operator {
    (
        $(#[$meta:meta])*
        $op:ident, $args:ident = $name:literal {
            $($(#[$field_meta:meta])* $field:ident: $kind:ident),* $(,)?
        }
    ) => {
        $(#[$meta])*
        pub struct $op;

        #[doc = concat!("The arguments of [`", stringify!($op), "`].")]
        pub struct $args<'a> {
            $($(#[$field_meta])* pub $field: operator!(@type 'a, $kind),)*
        }

        impl hlse::kernel::Op for $op {
            const NAME: &'static str = $name;
            type Args<'a> = $args<'a>;

            fn arguments<'a>(arguments: &'a mut $args<'_>) -> Vec<hlse::compute::Arg<'a>> {
                vec![$(operator!(@arg $kind, arguments.$field)),*]
            }

            fn from_arguments<'a>(arguments: Vec<hlse::compute::Arg<'a>>) -> hlse::Result<$args<'a>> {
                let [$($field),*] = hlse::kernel::listed(Self::NAME, arguments)?;
                Ok($args {
                    $($field: operator!(@from $kind, $field),)*
                })
            }
        }
    };

    (@type $lifetime:lifetime, read) => { &$lifetime hlse::tensor::Tensor };
    (@type $lifetime:lifetime, bound) => { &$lifetime hlse::tensor::Tensor };
    (@type $lifetime:lifetime, write) => { &$lifetime mut hlse::tensor::Tensor };
    (@type $lifetime:lifetime, opt_write) => { Option<&$lifetime mut hlse::tensor::Tensor> };
    (@type $lifetime:lifetime, float) => { f32 };
    (@type $lifetime:lifetime, integer) => { usize };

    (@arg read, $value:expr) => { hlse::compute::Arg::Read($value) };
    (@arg bound, $value:expr) => { hlse::compute::Arg::read_bound($value) };
    (@arg write, $value:expr) => { hlse::compute::Arg::Write(&mut *$value) };
    (@arg opt_write, $value:expr) => { hlse::compute::Arg::write_bound($value.as_deref_mut()) };
    (@arg float, $value:expr) => { hlse::compute::Arg::from($value) };
    (@arg integer, $value:expr) => { hlse::compute::Arg::from($value) };

    (@from read, $value:ident) => { $value.read()? };
    (@from bound, $value:ident) => { $value.bound()? };
    (@from write, $value:ident) => { $value.write()? };
    (@from opt_write, $value:ident) => { $value.bound_mut()? };
    (@from float, $value:ident) => { $value.float()? };
    (@from integer, $value:ident) => { $value.integer()? };
}

pub mod attention;
pub mod attn_overlap;
pub mod deepgemm_linear;
pub mod dspark;
pub mod engram;
pub mod h64_permute;
pub mod hyper;
pub mod indexer;
pub mod kv;
pub mod linear;
pub mod mega_mhc;
pub mod mega_moe;
pub mod moe;
pub mod rope;
pub mod router;
pub mod shared;

pub use attention::*;
pub use attn_overlap::*;
pub use deepgemm_linear::*;
pub use dspark::*;
pub use engram::*;
pub use h64_permute::*;
pub use hyper::*;
pub use indexer::*;
pub use kv::*;
pub use linear::*;
pub use mega_mhc::*;
pub use mega_moe::*;
pub use moe::*;
pub use rope::*;
pub use router::*;
pub use shared::*;

// ============================================================================
// Single Rust-side source of truth for CUDA-mirrored layout and bound constants
// ============================================================================
// Verified against the CUDA headers and sources by `tests::cuda_layout_constants_match_sources`.

const MIB: usize = 1024 * 1024;

/// Lamport data ring slot size (`lamport_rings::kDataSlotBytes`).
pub(super) const LAMPORT_DATA_SLOT_BYTES: usize = 8 * MIB;
/// Per-rank input lanes at the start of each Lamport data slot (`lamport_rings::kBtInBytes`).
pub(super) const LAMPORT_DATA_IN_BYTES: usize = 4 * MIB;
/// Lamport argmax ring slot size (`lamport_rings::kArgmaxSlotBytes`).
pub(super) const LAMPORT_ARGMAX_SLOT_BYTES: usize = 128 * 1024;
/// Total symmetric byte reservation of `deepseek-v41/lamport_rings` (`lamport_rings::kRingsBytes`).
pub(super) const LAMPORT_RINGS_BYTES: usize =
    3 * LAMPORT_DATA_SLOT_BYTES + 3 * LAMPORT_ARGMAX_SLOT_BYTES;
/// Local state reservation of `deepseek-v41/lamport_rings` (`lamport_rings::kRingsLocalBytes`).
pub(super) const LAMPORT_RINGS_LOCAL_BYTES: usize = 512;
/// BF16 `-0.0` empty sentinel packed in both halves of `lamport_rings::kNegZero2`.
pub(super) const LAMPORT_EMPTY: u16 = 0x8000;
/// Two-shot payload window (`lamport_rings::kTwoShotBytes`).
pub(super) const LAMPORT_TWO_SHOT_WINDOW_BYTES: usize = 24 * MIB;
/// Total symmetric byte reservation of `deepseek-v41/lamport_two_shot`
/// (`lamport_rings::kTwoShotRegionBytes`).
pub(super) const LAMPORT_TWO_SHOT_BYTES: usize = LAMPORT_TWO_SHOT_WINDOW_BYTES + 128;
/// Local state reservation of `deepseek-v41/lamport_two_shot`
/// (`lamport_rings::kTwoShotLocalBytes`).
pub(super) const LAMPORT_TWO_SHOT_LOCAL_BYTES: usize = 256;

/// Upper-bit op flags packed into `hlse_dsv41_lamport_call::op`
/// (`hc_allreduce_lamport_sm100.cu`).
pub(super) const LAMPORT_FLAG_SWIZZLE_SCALES: usize = 1 << 8;
pub(super) const LAMPORT_FLAG_INPUT_F32: usize = 1 << 9;
pub(super) const LAMPORT_FLAG_SKIP_PUBLISH: usize = 1 << 10;
/// Per-rank arrival counter stride (`hc_allreduce_lamport_sm100.cu::kArrivalStride`).
pub(super) const LAMPORT_ARRIVAL_STRIDE: usize = 256;
/// BF16 row width of the fused HC Lamport collective (`hc_allreduce_lamport_sm100.cu`).
pub(super) const LAMPORT_ROW_WIDTH: usize = 5120;
/// M-tile rows of the auxiliary `tcgen05` shared-expert kernels (`shared_overlap_sm100.cu::kTcgen05BM`).
pub(super) const SHARED_OVERLAP_TCGEN05_BM: usize = 64;
/// CTA budget of the auxiliary `tcgen05` shared-expert kernels
/// (`shared_overlap_sm100.cu::kTcgen05CtaBudget`).
pub(super) const SHARED_OVERLAP_TCGEN05_CTA_BUDGET: usize = 20;
/// Maximum routed rows folded into an FP32 input (`hc_allreduce_lamport_sm100.cu::kMaxRoutes`).
pub(super) const LAMPORT_MAX_ROUTES: usize = 6;

/// Split-K partial buffer length in FP32 elements (`router_overlap_sm100.cu::kMaxPartialFloats`).
pub(crate) const ROUTER_PARTIALS: usize = 1_048_576;
/// Split-K CTA arrival counter words (`router_overlap_sm100.cu::kCounters`).
pub(crate) const ROUTER_COUNTERS: usize = 64;
/// Maximum tokens written by the router's one-cluster `gate_route` record (`routed_route.cuh`).
pub(crate) const ROUTER_RECORD_TOKENS: usize = 8;

/// Maximum Engram layers combined in one lookup / mailbox (`engram_overlap_sm100.cu::kMaxEngramLayers`).
pub(crate) const ENGRAM_MAX_LAYERS: usize = 4;
/// Maximum batch tokens for side-stream Engram WKV prefetch overlap.
pub(crate) const ENGRAM_PREFETCH_MAX_ROWS: usize = 8;
/// Maximum batch tokens using fused `tcgen05` `quant + wkv_quarter + multimem_publish`.
pub(crate) const ENGRAM_FUSED_WKV_MAX_ROWS: usize = 64;
/// Maximum batch tokens served by the TP-sharded symmetric Engram mailbox: covers speculative
/// verification batches up to 80 concurrent 4-token requests (`320` tokens; `<= 64` uses fused
/// `op = 1`, `65..=320` computes the `1/TP` quarter via `BlockLinear`/`Mxfp8Gemm` and publishes
/// through `op = 3`).
pub(crate) const ENGRAM_SHARDED_MAX_ROWS: usize = 320;
/// Layers ahead of a late Engram layer to fork its side-stream WKV quarter + publish.
pub(crate) const ENGRAM_LATE_LEAD: usize = 4;
/// Control state stride per Engram layer in `mailbox.local`
/// (`engram_overlap_sm100.cu::kControlStrideBytes`).
pub(super) const ENGRAM_CONTROL_STRIDE_BYTES: usize = 64;

/// Maximum query rows per fused Level-2 reindex cluster launch (`reindex_select_sm100.cu::kMaxRows`).
pub(crate) const REINDEX_MAX_ROWS: usize = 8;

/// Maximum tokens served by the 8-row-tile routed-expert chain (`routed_moe_sm100.cu::kMaxRows`).
pub(crate) const ROUTED_MAX_TOKENS: usize = 48;
/// Compiled hidden width of the 8-row-tile routed-expert chain (`routed_moe_sm100.cu::kHidden`).
pub(super) const ROUTED_HIDDEN: usize = 5120;
/// Compiled per-rank intermediate slice of the 8-row-tile routed-expert chain (`routed_moe_sm100.cu::kSlice`).
pub(super) const ROUTED_SLICE: usize = 576;
/// Maximum held experts supported by the 8-row-tile routed-expert chain (`routed_moe_sm100.cu::kMaxExperts`).
pub(super) const ROUTED_MAX_EXPERTS: usize = 384;
/// Warp-wide expert alignment and maximum active routes per token of `routed_route.cu`.
pub(super) const ROUTED_EXPERT_ALIGN: usize = 32;
pub(super) const ROUTED_MAX_TOP: usize = 8;

/// Self-authored Blackwell `sm_100a` CUDA C++ / `tcgen05` Sparse Attention cubins.
pub(super) const ATTEND_SM100: Source = Source::Cuda {
    files: &[
        hlse::kernel_file!("attend_sm100_build.py", "attend_sm100_build.py"),
        hlse::kernel_file!("attend_sm100.cu", "attend_sm100.cu"),
    ],
    module: "attend_sm100_build",
};

/// Direct 1:1 FlashMLA SM100 `v41fp4_h64_decode_nonorm` / `v41_h64_decode_nonorm` native CUDA
/// module (dual-rail `tcgen05.mma.ws` + CLC persistent + adaptive MMA issue + HLSE 16-plane
/// `cp.async` KV gather + `O_SCALE_MN_U32` direct scale output).
pub(super) const FLASHMLA_V41_H64_SM100: Source = Source::Cuda {
    files: &[
        hlse::kernel_file!(
            "flashmla_v41_h64_sm100_build.py",
            "flashmla_v41_h64_sm100_build.py"
        ),
        hlse::kernel_file!("flashmla_v41_h64_sm100.cu", "flashmla_v41_h64_sm100.cu"),
        hlse::kernel_file!("flashmla/params.h", "flashmla/params.h"),
        hlse::kernel_file!(
            "flashmla/cuda_kernels/defines.h",
            "flashmla/cuda_kernels/defines.h"
        ),
        hlse::kernel_file!(
            "flashmla/cuda_kernels/kv_cache_format.h",
            "flashmla/cuda_kernels/kv_cache_format.h"
        ),
        hlse::kernel_file!(
            "flashmla/cuda_kernels/utils.h",
            "flashmla/cuda_kernels/utils.h"
        ),
        hlse::kernel_file!(
            "flashmla/cuda_kernels/sm100/common_subroutine.h",
            "flashmla/cuda_kernels/sm100/common_subroutine.h"
        ),
        hlse::kernel_file!(
            "flashmla/cuda_kernels/sm100/helpers.h",
            "flashmla/cuda_kernels/sm100/helpers.h"
        ),
        hlse::kernel_file!(
            "flashmla/kerutils/kerutils.cuh",
            "flashmla/kerutils/kerutils.cuh"
        ),
        hlse::kernel_file!(
            "flashmla/kerutils/common/common.h",
            "flashmla/kerutils/common/common.h"
        ),
        hlse::kernel_file!(
            "flashmla/kerutils/host/host.h",
            "flashmla/kerutils/host/host.h"
        ),
        hlse::kernel_file!(
            "flashmla/kerutils/device/device.cuh",
            "flashmla/kerutils/device/device.cuh"
        ),
        hlse::kernel_file!(
            "flashmla/kerutils/device/cuda/common.h",
            "flashmla/kerutils/device/cuda/common.h"
        ),
        hlse::kernel_file!(
            "flashmla/kerutils/device/cuda/sm80/helpers.cuh",
            "flashmla/kerutils/device/cuda/sm80/helpers.cuh"
        ),
        hlse::kernel_file!(
            "flashmla/kerutils/device/cuda/sm80/intrinsics.cuh",
            "flashmla/kerutils/device/cuda/sm80/intrinsics.cuh"
        ),
        hlse::kernel_file!(
            "flashmla/kerutils/device/cuda/sm90/helpers.cuh",
            "flashmla/kerutils/device/cuda/sm90/helpers.cuh"
        ),
        hlse::kernel_file!(
            "flashmla/kerutils/device/cuda/sm90/intrinsics.cuh",
            "flashmla/kerutils/device/cuda/sm90/intrinsics.cuh"
        ),
        hlse::kernel_file!(
            "flashmla/kerutils/device/cuda/sm100/gemm.cuh",
            "flashmla/kerutils/device/cuda/sm100/gemm.cuh"
        ),
        hlse::kernel_file!(
            "flashmla/kerutils/device/cuda/sm100/helpers.cuh",
            "flashmla/kerutils/device/cuda/sm100/helpers.cuh"
        ),
        hlse::kernel_file!(
            "flashmla/kerutils/device/cuda/sm100/intrinsics.cuh",
            "flashmla/kerutils/device/cuda/sm100/intrinsics.cuh"
        ),
        hlse::kernel_file!(
            "flashmla/kerutils/device/cuda/sm100/tma_cta_group2_nosplit.cuh",
            "flashmla/kerutils/device/cuda/sm100/tma_cta_group2_nosplit.cuh"
        ),
    ],
    module: "flashmla_v41_h64_sm100_build",
};

/// Self-authored Blackwell `sm_100a` CUDA C++ / `tcgen05` HC, RoPE, and quant cubins.
pub(super) const HC_ROPE_QUANT_SM100: Source = Source::Cuda {
    files: &[
        hlse::kernel_file!(
            "hc_rope_quant_sm100_build.py",
            "hc_rope_quant_sm100_build.py"
        ),
        hlse::kernel_file!("hc_rope_quant_sm100.cu", "hc_rope_quant_sm100.cu"),
        hlse::kernel_file!("engram_hash.cuh", "engram_hash.cuh"),
        // The fused q-norm `wq_b` the split kernel's `after_query` variant follows, whose release
        // after its wait the build verifies, and the headers it includes.
        hlse::kernel_file!("block_linear_sm100.cu", "block_linear_sm100.cu"),
        hlse::kernel_file!("device_state.cuh", "device_state.cuh"),
        hlse::kernel_file!("lamport_rings.cuh", "lamport_rings.cuh"),
    ],
    module: "hc_rope_quant_sm100_build",
};

/// The hyper-connection spread beside the main stream: a native module that forks a per-stream
/// auxiliary stream, runs the width-split mix and Sinkhorn weights there, and joins it where the
/// next block reads the weights.
pub(super) const HC_SPREAD_OVERLAP_SM100: Source = Source::Cuda {
    files: &[
        hlse::kernel_file!("hc_spread_overlap_build.py", "hc_spread_overlap_build.py"),
        hlse::kernel_file!("hc_spread_overlap_sm100.cu", "hc_spread_overlap_sm100.cu"),
        hlse::kernel_file!("device_state.cuh", "device_state.cuh"),
        hlse::kernel_file!("overlap_launch.cuh", "overlap_launch.cuh"),
    ],
    module: "hc_spread_overlap_build",
};

/// Native Blackwell `sm_100a` single-launch 2SM persistent symmetric MegaMoE for `DEP`
/// (`Axis::Experts`).
pub(super) const MEGA_MOE_SM100: Source = Source::Cuda {
    files: &[
        hlse::kernel_file!("mega_moe_sm100_build.py", "mega_moe_sm100_build.py"),
        hlse::kernel_file!("mega_moe_sm100.cu", "mega_moe_sm100.cu"),
        hlse::kernel_file!("device_state.cuh", "device_state.cuh"),
    ],
    module: "mega_moe_sm100_build",
};

/// Native Blackwell `sm_100a` persistent DeepGEMM Mega-mHC shifted boundary fusion.
pub(super) const MEGA_MHC_SM100: Source = Source::Cuda {
    files: &[
        hlse::kernel_file!("mega_mhc_sm100_build.py", "mega_mhc_sm100_build.py"),
        hlse::kernel_file!("mega_mhc_sm100.cu", "mega_mhc_sm100.cu"),
        hlse::kernel_file!("device_state.cuh", "device_state.cuh"),
    ],
    module: "mega_mhc_sm100_build",
};

/// Load-time `sm_100a` 0-ULP weight/scale permutations for unsharded 64-head attention
/// (`wq_b` rows and `wo_a` columns).
pub(super) const H64_WEIGHT_PERMUTE_SM100: Source = Source::Cuda {
    files: &[
        hlse::kernel_file!(
            "h64_weight_permute_sm100_build.py",
            "h64_weight_permute_sm100_build.py"
        ),
        hlse::kernel_file!("h64_weight_permute_sm100.cu", "h64_weight_permute_sm100.cu"),
    ],
    module: "h64_weight_permute_sm100_build",
};

/// Zero-barrier 3-ring NVSwitch Multimem Lamport collectives (`AllReduce + hc_post + hc_reduce +
/// rms_norm + MXFP8 quant`, standalone BF16 `AllReduce`, and distributed `ReduceArgmax`).
pub(super) const HC_ALLREDUCE_LAMPORT_SM100: Source = Source::Cuda {
    files: &[
        hlse::kernel_file!(
            "hc_allreduce_lamport_build.py",
            "hc_allreduce_lamport_build.py"
        ),
        hlse::kernel_file!(
            "hc_allreduce_lamport_sm100.cu",
            "hc_allreduce_lamport_sm100.cu"
        ),
        hlse::kernel_file!("device_state.cuh", "device_state.cuh"),
        hlse::kernel_file!("lamport_rings.cuh", "lamport_rings.cuh"),
    ],
    module: "hc_allreduce_lamport_build",
};

/// Multiprocessor count of the active device, queried from its runtime properties.
///
/// Used by launch geometry that fills the machine's slots rather than a fixed program count,
/// and by kernels whose programs wait on a predecessor only as late as their inputs require.
pub(crate) fn device_sms() -> Result<usize> {
    Ok(usize::try_from(compute::properties()?.multiprocessors)
        .unwrap_or(1)
        .max(1))
}

/// Whether the active device is Blackwell SM10x (`major == 10`), the architecture family required
/// by modules that emit architecture-pinned `tcgen05` (`sm_100a`) instructions.
pub(crate) fn supports_tcgen05_sm10x() -> Result<bool> {
    Ok(compute::properties()?.capability.0 == 10)
}

/// Whether the active device meets at least `(major, minor)` compute capability. Used by portable
/// CUDA / PDL / Lamport paths that do not emit architecture-pinned `tcgen05` instructions, so
/// newer architectures (e.g. SM110/SM120+) stay on the fast native paths.
pub(crate) fn capability_at_least(major: u32, minor: u32) -> Result<bool> {
    Ok(compute::properties()?.capability >= (major, minor))
}

/// The programs, each the function of its operator's name in a module of that name: one source,
/// the file named for each.
const PROGRAMS: [&str; 36] = [
    "block_linear",
    "bf16_linear",
    "linear_sum",
    "swiglu_quant",
    "route",
    "align",
    "quantize",
    "expert_gemm",
    "expert_act_quant",
    "combine",
    "hc_mix",
    "hc_mix_weights",
    "hc_reduce",
    "hc_post",
    "hc_embed",
    "rope_heads",
    "rope_heads_index",
    "split_q_kv_norm",
    "compress",
    "index_score_full",
    "select_topk_full",
    "select_candidate_blocks",
    "index_score_candidates",
    "select_topk_candidates",
    "attend",
    "attend_sum",
    "commit",
    "engram_hash",
    "engram_lookup",
    "engram_gate",
    "stream_mean_cat",
    "dspark_write_context",
    "dspark_build_block",
    "dspark_attend",
    "dspark_pack_drafts",
    "dspark_pop_draft",
];

/// The file of every program's module, `<program>.py`, each the package's kernel source
/// `deepseek_v41.py`, which holds every program.
const FILES: [File; 36] = [
    hlse::kernel_file!("block_linear.py", "deepseek_v41.py"),
    hlse::kernel_file!("bf16_linear.py", "deepseek_v41.py"),
    hlse::kernel_file!("linear_sum.py", "deepseek_v41.py"),
    hlse::kernel_file!("swiglu_quant.py", "deepseek_v41.py"),
    hlse::kernel_file!("route.py", "deepseek_v41.py"),
    hlse::kernel_file!("align.py", "deepseek_v41.py"),
    hlse::kernel_file!("quantize.py", "deepseek_v41.py"),
    hlse::kernel_file!("expert_gemm.py", "deepseek_v41.py"),
    hlse::kernel_file!("expert_act_quant.py", "deepseek_v41.py"),
    hlse::kernel_file!("combine.py", "deepseek_v41.py"),
    hlse::kernel_file!("hc_mix.py", "deepseek_v41.py"),
    hlse::kernel_file!("hc_mix_weights.py", "deepseek_v41.py"),
    hlse::kernel_file!("hc_reduce.py", "deepseek_v41.py"),
    hlse::kernel_file!("hc_post.py", "deepseek_v41.py"),
    hlse::kernel_file!("hc_embed.py", "deepseek_v41.py"),
    hlse::kernel_file!("rope_heads.py", "deepseek_v41.py"),
    hlse::kernel_file!("rope_heads_index.py", "deepseek_v41.py"),
    hlse::kernel_file!("split_q_kv_norm.py", "deepseek_v41.py"),
    hlse::kernel_file!("compress.py", "deepseek_v41.py"),
    hlse::kernel_file!("index_score_full.py", "deepseek_v41.py"),
    hlse::kernel_file!("select_topk_full.py", "deepseek_v41.py"),
    hlse::kernel_file!("select_candidate_blocks.py", "deepseek_v41.py"),
    hlse::kernel_file!("index_score_candidates.py", "deepseek_v41.py"),
    hlse::kernel_file!("select_topk_candidates.py", "deepseek_v41.py"),
    hlse::kernel_file!("attend.py", "deepseek_v41.py"),
    hlse::kernel_file!("attend_sum.py", "deepseek_v41.py"),
    hlse::kernel_file!("commit.py", "deepseek_v41.py"),
    hlse::kernel_file!("engram_hash.py", "deepseek_v41.py"),
    hlse::kernel_file!("engram_lookup.py", "deepseek_v41.py"),
    hlse::kernel_file!("engram_gate.py", "deepseek_v41.py"),
    hlse::kernel_file!("stream_mean_cat.py", "deepseek_v41.py"),
    hlse::kernel_file!("dspark_write_context.py", "deepseek_v41.py"),
    hlse::kernel_file!("dspark_build_block.py", "deepseek_v41.py"),
    hlse::kernel_file!("dspark_attend.py", "deepseek_v41.py"),
    hlse::kernel_file!("dspark_pack_drafts.py", "deepseek_v41.py"),
    hlse::kernel_file!("dspark_pop_draft.py", "deepseek_v41.py"),
];

/// Triton's pointer type of a tensor's elements. Every operand is a tensor the base allocated or
/// a weight, whose rows start on sixteen-byte bounds.
fn pointer(tensor: &Tensor) -> Value {
    let name = match tensor.dtype() {
        DType::Bf16 => "*bf16",
        DType::F16 => "*fp16",
        DType::F32 => "*fp32",
        DType::Fp8 => "*fp8e4nv",
        DType::I32 => "*i32",
        DType::I64 => "*i64",
        DType::U32 => "*u32",
        // Triton has no E8M0 element: a block scale is addressed as its byte.
        DType::U8 | DType::E8m0 => "*u8",
        DType::I8 => "*i8",
        DType::I16 => "*i16",
        DType::F64 => "*fp64",
    };
    Value::Type {
        name,
        aligned: true,
    }
}

/// One launch argument of a program, in its parameter order, by its parameter's name.
pub(super) enum Param<'a> {
    Read(&'static str, &'a Tensor),
    Write(&'static str, &'a mut Tensor),
    /// An `i64`.
    Int(&'static str, usize),
    /// An `fp32`.
    Float(&'static str, f32),
}

/// Compiles the Triton function `kernel` for its arguments' types and `constants` (its
/// `constexpr` parameters and launch options), and launches it over `grid`.
pub(super) fn launch(
    kernel: &'static str,
    params: Vec<Param<'_>>,
    constants: &[Constant],
    grid: [usize; 3],
) -> Result<()> {
    let mut compiled: Vec<Constant> = constants.to_vec();
    let mut arguments = Vec::with_capacity(params.len());
    for param in params {
        match param {
            Param::Read(name, tensor) => {
                compiled.push((name, pointer(tensor)));
                arguments.push(Arg::Read(tensor));
            }
            Param::Write(name, tensor) => {
                compiled.push((name, pointer(tensor)));
                arguments.push(Arg::Write(tensor));
            }
            Param::Int(name, value) => {
                // Integers are not specialized on their divisibility by 16: a rank's own offset
                // (its first expert or n-gram row) would otherwise give each tensor-parallel rank
                // a module key of its own; unspecialized, every rank shares one key per program.
                compiled.push((
                    name,
                    Value::Type {
                        name: "i64",
                        aligned: false,
                    },
                ));
                arguments.push(Arg::from(value));
            }
            Param::Float(name, value) => {
                compiled.push((
                    name,
                    Value::Type {
                        name: "fp32",
                        aligned: false,
                    },
                ));
                arguments.push(Arg::from(value));
            }
        }
    }

    let Some(index) = PROGRAMS.iter().position(|program| *program == kernel) else {
        return Err(Error::new(format!("no program `{kernel}`")));
    };
    let source = Source::Triton {
        files: std::slice::from_ref(&FILES[index]),
        module: PROGRAMS[index],
        kernel,
    };
    let module = compute::module(source, &compiled)?;
    compute::launch(&module, Grid { blocks: grid }, &mut arguments)
}

/// A program's warps.
pub(super) fn warps(count: i64) -> Constant {
    ("num_warps", Value::Integer(count))
}

/// The lanes the programs over a batch's requests search its offsets in: a power of two
/// beyond the batch's requests.
pub(super) fn request_lanes(offsets: &Tensor) -> Constant {
    (
        "REQUESTS",
        Value::from(offsets.len().next_power_of_two().max(2)),
    )
}

/// Registers each operator's kernel, which the model calls with the interface's `call`.
pub fn register() {
    linear::register();
    deepgemm_linear::register();
    h64_permute::register();
    moe::register();
    mega_mhc::register();
    mega_moe::register();
    hyper::register();
    rope::register();
    kv::register();
    indexer::register();
    attention::register();
    attn_overlap::register();
    engram::register();
    dspark::register();
    router::register();
    shared::register();
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Extracts the right-hand side of a `constexpr <type> <name> = <expr>;` declaration from a
    /// CUDA header/source file so byte-layout constants stay locked across Rust and CUDA.
    fn cuda_constexpr_rhs<'a>(source: &'a str, name: &str) -> &'a str {
        for line in source.lines() {
            let trimmed = line.trim();
            if !trimmed.contains("constexpr") {
                continue;
            }
            let Some((_, after_name)) = trimmed.split_once(name) else {
                continue;
            };
            let rest = after_name.trim_start();
            let Some(after_eq) = rest.strip_prefix('=') else {
                continue;
            };
            let rhs = after_eq
                .split(';')
                .next()
                .expect("constexpr line must end with ';'")
                .trim();
            return rhs;
        }
        panic!("missing constexpr `{name}` in CUDA source");
    }

    fn parse_cuda_int(token: &str) -> usize {
        let cleaned = token
            .trim()
            .trim_end_matches("ULL")
            .trim_end_matches("LL")
            .trim_end_matches('u')
            .trim_end_matches('U');
        if let Some(hex) = cleaned
            .strip_prefix("0x")
            .or_else(|| cleaned.strip_prefix("0X"))
        {
            usize::from_str_radix(hex, 16).expect("valid hex CUDA integer")
        } else {
            cleaned
                .parse::<usize>()
                .expect("valid decimal CUDA integer")
        }
    }

    fn eval_cuda_expr(expr: &str) -> usize {
        if let Some((lhs, rhs)) = expr.split_once("<<") {
            return parse_cuda_int(lhs) << parse_cuda_int(rhs);
        }
        expr.split('*').map(parse_cuda_int).product()
    }

    #[test]
    fn cuda_layout_constants_match_sources() {
        let rings = include_str!("../../kernels/lamport_rings.cuh");
        assert_eq!(
            eval_cuda_expr(cuda_constexpr_rhs(rings, "kDataSlotBytes")),
            LAMPORT_DATA_SLOT_BYTES
        );
        assert_eq!(
            eval_cuda_expr(cuda_constexpr_rhs(rings, "kBtInBytes")),
            LAMPORT_DATA_IN_BYTES
        );
        assert_eq!(
            eval_cuda_expr(cuda_constexpr_rhs(rings, "kArgmaxSlotBytes")),
            LAMPORT_ARGMAX_SLOT_BYTES
        );
        assert_eq!(
            eval_cuda_expr(cuda_constexpr_rhs(rings, "kRingsLocalBytes")),
            LAMPORT_RINGS_LOCAL_BYTES
        );
        assert_eq!(
            eval_cuda_expr(cuda_constexpr_rhs(rings, "kTwoShotBytes")),
            LAMPORT_TWO_SHOT_WINDOW_BYTES
        );
        assert_eq!(
            eval_cuda_expr(cuda_constexpr_rhs(rings, "kTwoShotLocalBytes")),
            LAMPORT_TWO_SHOT_LOCAL_BYTES
        );
        let neg_zero2 = eval_cuda_expr(cuda_constexpr_rhs(rings, "kNegZero2"));
        let expected_sentinel = usize::from(LAMPORT_EMPTY) | (usize::from(LAMPORT_EMPTY) << 16);
        assert_eq!(neg_zero2, expected_sentinel);

        // Derived byte-layout invariants matching lamport_rings.cuh static_asserts.
        assert_eq!(LAMPORT_DATA_IN_BYTES * 2, LAMPORT_DATA_SLOT_BYTES);
        assert_eq!(
            LAMPORT_RINGS_BYTES,
            3 * LAMPORT_DATA_SLOT_BYTES + 3 * LAMPORT_ARGMAX_SLOT_BYTES
        );
        assert_eq!(LAMPORT_TWO_SHOT_BYTES, LAMPORT_TWO_SHOT_WINDOW_BYTES + 128);

        let lamport = include_str!("../../kernels/hc_allreduce_lamport_sm100.cu");
        assert_eq!(
            eval_cuda_expr(cuda_constexpr_rhs(lamport, "kFlagSwizzleScales")),
            LAMPORT_FLAG_SWIZZLE_SCALES
        );
        assert_eq!(
            eval_cuda_expr(cuda_constexpr_rhs(lamport, "kFlagInputF32")),
            LAMPORT_FLAG_INPUT_F32
        );
        assert_eq!(
            eval_cuda_expr(cuda_constexpr_rhs(lamport, "kFlagSkipPublish")),
            LAMPORT_FLAG_SKIP_PUBLISH
        );
        assert_eq!(
            eval_cuda_expr(cuda_constexpr_rhs(lamport, "kMaxRoutes")),
            LAMPORT_MAX_ROUTES
        );
        assert_eq!(
            eval_cuda_expr(cuda_constexpr_rhs(lamport, "kArrivalStride")),
            LAMPORT_ARRIVAL_STRIDE
        );

        let shared_overlap = include_str!("../../kernels/shared_overlap_sm100.cu");
        assert_eq!(
            eval_cuda_expr(cuda_constexpr_rhs(shared_overlap, "kTcgen05BM")),
            SHARED_OVERLAP_TCGEN05_BM
        );
        assert_eq!(
            eval_cuda_expr(cuda_constexpr_rhs(shared_overlap, "kTcgen05CtaBudget")),
            SHARED_OVERLAP_TCGEN05_CTA_BUDGET
        );

        let router = include_str!("../../kernels/router_overlap_sm100.cu");
        assert_eq!(
            eval_cuda_expr(cuda_constexpr_rhs(router, "kMaxPartialFloats")),
            ROUTER_PARTIALS
        );
        assert_eq!(
            eval_cuda_expr(cuda_constexpr_rhs(router, "kCounters")),
            ROUTER_COUNTERS
        );

        let engram = include_str!("../../kernels/engram_overlap_sm100.cu");
        assert_eq!(
            eval_cuda_expr(cuda_constexpr_rhs(engram, "kMaxEngramLayers")),
            ENGRAM_MAX_LAYERS
        );
        assert_eq!(
            eval_cuda_expr(cuda_constexpr_rhs(engram, "kControlStrideBytes")),
            ENGRAM_CONTROL_STRIDE_BYTES
        );

        let reindex = include_str!("../../kernels/reindex_select_sm100.cu");
        assert_eq!(
            eval_cuda_expr(cuda_constexpr_rhs(reindex, "kMaxRows")),
            REINDEX_MAX_ROWS
        );

        let routed = include_str!("../../kernels/routed_moe_sm100.cu");
        assert_eq!(
            eval_cuda_expr(cuda_constexpr_rhs(routed, "kMaxRows")),
            ROUTED_MAX_TOKENS
        );
        assert_eq!(
            eval_cuda_expr(cuda_constexpr_rhs(routed, "kRouteRows")),
            ROUTER_RECORD_TOKENS
        );
        assert_eq!(
            eval_cuda_expr(cuda_constexpr_rhs(routed, "kHidden")),
            ROUTED_HIDDEN
        );
        assert_eq!(
            eval_cuda_expr(cuda_constexpr_rhs(routed, "kSlice")),
            ROUTED_SLICE
        );
        assert_eq!(
            eval_cuda_expr(cuda_constexpr_rhs(routed, "kMaxExperts")),
            ROUTED_MAX_EXPERTS
        );

        // High-concurrency speculative verify overlap caps: router bitmask align and shared-expert
        // overlap cover up to c80 (`320` tokens); auxiliary `hc_spread` overlap extends to `512`
        // tokens (32 tiles of 16 -> `<= 64` CTAs `<= sms / 2`) to eliminate the `c=192` main-stream
        // spread cliff without changing FP32 precision.
        const {
            assert!(ENGRAM_SHARDED_MAX_ROWS == 320);
            assert!(ENGRAM_SHARDED_MAX_ROWS >= ENGRAM_FUSED_WKV_MAX_ROWS);
            assert!(hyper::SPREAD_OVERLAP_MAX_TOKENS == 512);
            assert!(router::ROUTER_ROUTE_ALIGN_MAX_TOKENS == 320);
            assert!(router::router_mega_stage_max_tokens(384) == MEGA_MOE_MAX_TOKENS);
            assert!(router::router_mega_stage_max_tokens(128) == MEGA_MOE_MAX_TOKENS);
            assert!(shared::SHARED_DOWN_OVERLAP_MAX_TOKENS == 320);
            assert!(shared::SHARED_DOWN_OVERLAP_MAX_TOKENS == 5 * SHARED_OVERLAP_TCGEN05_BM);
            assert!(moe::SHARED_UP_DSMEM_MAX_ROWS == 320);
            assert!(BLOCK_LINEAR_MAX_ROWS == 512);
        }
        assert_eq!(
            hyper::hc_post_reduce_norm_quant_tier(148, 148),
            ("hc_post_reduce_norm_quant_cluster_sm100", Some(4))
        );
        assert_eq!(
            hyper::hc_post_reduce_norm_quant_tier(222, 148),
            ("hc_post_reduce_norm_quant_cluster_sm100", Some(2))
        );
        assert_eq!(
            hyper::hc_post_reduce_norm_quant_tier(384, 148),
            ("hc_post_reduce_norm_quant_sm100", None)
        );
        assert_eq!(
            hyper::hc_post_reduce_norm_quant_tier(512, 148),
            ("hc_post_reduce_norm_quant_stream_sm100", None)
        );
        let router_overlap = include_str!("../../kernels/router_overlap_sm100.cu");
        assert_eq!(
            eval_cuda_expr(cuda_constexpr_rhs(router_overlap, "kMaxAlignWords")) * 32,
            router::ROUTER_ROUTE_ALIGN_MAX_TOKENS
        );
        // Guard against single-pass `const int t = tid >> 1;` truncation on `tokens > 256`.
        assert!(
            !router_overlap.contains("const int t = tid >> 1;"),
            "router_overlap_sm100.cu must loop `t += kThreads >> 1` when kMaxAlignTokens > 256"
        );
        let shared_up = include_str!("../../kernels/moe_shared_up_sm100.cu");
        assert_eq!(
            eval_cuda_expr(cuda_constexpr_rhs(shared_up, "kSharedUpDsmemMaxRows")),
            moe::SHARED_UP_DSMEM_MAX_ROWS
        );
    }

    #[test]
    fn expert_down_join_threshold_scales_with_device_sms() {
        // Matrix: tokens in {1, 16, 32, 64, 68} (top = 6, held = 384) x sms in {64, 148, 192}.
        let cases = [
            // 148 SMs (tile = 16 => max_ctas = 296): tokens 1..=32 join before ExpertDown; 64 overlaps.
            (1, 148, true),
            (16, 148, true),
            (32, 148, true),
            (64, 148, false),
            // 64 SMs (max_ctas = 128): tokens 32 (192 tiles) already saturates and overlaps.
            (1, 64, true),
            (16, 64, true),
            (32, 64, false),
            (64, 64, false),
            // 192 SMs (max_ctas = 384): tokens 64 (384 tiles) still joins; 68 (385 tiles) overlaps.
            (1, 192, true),
            (16, 192, true),
            (32, 192, true),
            (64, 192, true),
            (68, 192, false),
        ];
        for (tokens, sms, expected) in cases {
            let grouping = Grouping::new(tokens * 6, 384);
            assert_eq!(
                expert_down_joins_before(grouping, sms),
                expected,
                "tokens={tokens} tiles={} sms={sms}",
                grouping.tiles
            );
        }
    }

    #[test]
    fn expert_up_split_k_scales_with_device_sms() {
        let width = 576;
        let depth = 5120;
        // 148 SMs (2 * sms = 296, max_ctas = 444):
        assert_eq!(
            select_expert_up_split_k(Grouping::new(6, 384), width, depth, 3 * 148, 148),
            8
        );
        assert_eq!(
            select_expert_up_split_k(Grouping::new(8 * 6, 384), width, depth, 3 * 148, 148),
            4
        );
        assert_eq!(
            select_expert_up_split_k(Grouping::new(32 * 6, 384), width, depth, 3 * 148, 148),
            4
        );
        assert_eq!(
            select_expert_up_split_k(Grouping::new(64 * 6, 384), width, depth, 3 * 148, 148),
            1
        );
        // Smaller SM count (64 SMs => 2 * sms = 128): tokens=32 (192 tiles) drops split-K.
        assert_eq!(
            select_expert_up_split_k(Grouping::new(32 * 6, 384), width, depth, 3 * 64, 64),
            1
        );
        // Wider SM count (192 SMs => 2 * sms = 384): tokens=64 (384 tiles) keeps split-K.
        assert_eq!(
            select_expert_up_split_k(Grouping::new(64 * 6, 384), width, depth, 3 * 192, 192),
            4
        );
        // Whole-expert DEP4 (`width = 2304`, 18 128-col tiles/expert, `held = 96`): mid/high batch
        // already saturates 148 SMs (`base_ctas_128 > 10 * sms`), so skip split-K (`mode = 0`);
        // tiny batch (`c = 1`, 24 tiles -> 432 128-col tiles) keeps `split_k = 4`.
        assert_eq!(
            select_expert_up_split_k(
                Grouping::for_sharded(256 * 6, 96, 4),
                2304,
                depth,
                3 * 148,
                148
            ),
            1
        );
        assert_eq!(
            select_expert_up_split_k(Grouping::new(48 * 3, 128), 2304, depth, 3 * 148, 148),
            1
        );
        assert_eq!(
            select_expert_up_split_k(
                Grouping::for_sharded(4 * 6, 96, 4),
                2304,
                depth,
                3 * 148,
                148
            ),
            4
        );
    }

    #[test]
    fn linear_schedules_scale_with_device_sms() {
        // `wo_b` (columns = 5120, depth = 2048): BlockLinear and BlockLinearPublish share one chooser.
        assert_eq!(
            linear::select_sm100_tcgen05_schedule(1, 32, 5120, 2048, true, 128, 148),
            (32, 2)
        );
        assert_eq!(
            linear::select_sm100_tcgen05_schedule(1, 32, 5120, 2048, true, 64, 148),
            (32, 2)
        );
        // At 64 rows on 148 SMs, stepping BM 64 -> 32 fills 80 CTAs and runs single-pass.
        assert_eq!(
            linear::select_sm100_tcgen05_schedule(1, 64, 5120, 2048, true, 128, 148),
            (32, 1)
        );
        // On a narrower 64-SM device, 64 rows keeps BM=64 (40 CTAs) and single-pass (`64 / 40 == 1`).
        assert_eq!(
            linear::select_sm100_tcgen05_schedule(1, 64, 5120, 2048, true, 128, 64),
            (64, 1)
        );
        // Deep-K projections (`depth > 2048`, e.g., DEP4 unsharded `wo_b` K=8192 and DSpark
        // `main_proj` K=15360) fill the 2-CTA/SM wave budget instead of stalling at 54% occupancy.
        assert_eq!(
            linear::select_sm100_tcgen05_schedule(1, 64, 5120, 8192, true, 128, 148),
            (64, 4)
        );
        assert_eq!(
            linear::select_sm100_tcgen05_schedule(1, 64, 5120, 15360, true, 128, 148),
            (64, 6)
        );
        // Publish (`max_bm = 64`) never returns BM=128 even when rows > 64 on wide SM counts.
        let (pub_bm, _) = linear::select_sm100_tcgen05_schedule(1, 96, 5120, 2048, true, 64, 256);
        assert!(matches!(pub_bm, 32 | 64));

        // High-concurrency c68/c72/c80 (`272/288/320` tokens): single-pass BM=128 on `wo_b` and
        // `wq_b`, and `c4_dsmem` (`op=7`) covers `<= 28` clusters up to `BLOCK_LINEAR_MAX_ROWS`.
        for rows in [272usize, 288, 320] {
            assert_eq!(
                linear::select_sm100_tcgen05_schedule(1, rows, 5120, 2048, true, 128, 148),
                (128, 1)
            );
            assert_eq!(
                linear::select_sm100_tcgen05_schedule(1, rows, 8192, 1280, true, 128, 148),
                (128, 1)
            );
            assert_eq!(linear::select_sm100_c4_bm(rows, 1152, 5120, 148), Some(128));
            assert_eq!(linear::select_sm100_c4_bm(rows, 1792, 5120, 148), None);
        }
        assert_eq!(linear::select_sm100_c4_bm(256, 1792, 5120, 148), Some(128));
        assert_eq!(linear::select_sm100_c4_bm(513, 1152, 5120, 148), None);

        // Grouped `wo_a` (`groups=8, columns=1024, depth=4096`) fills the 2-CTA/SM wave budget
        // (`2 * sms = 296`) with `splits=2` across high-concurrency `K=5` decode (`rows=192..384`),
        // and falls back to `splits=1` once `base_tiles >= 2 * sms`.
        assert_eq!(
            linear::select_block_linear_quant_schedule(8, 192, 1024, 4096, 148),
            (128, 2, 2048, 256)
        );
        assert_eq!(
            linear::select_block_linear_quant_schedule(8, 288, 1024, 4096, 148),
            (128, 2, 2048, 296)
        );
        assert_eq!(
            linear::select_block_linear_quant_schedule(8, 640, 1024, 4096, 148),
            (128, 1, 4096, 296)
        );

        // Triton and BF16 fallback schedules derive split-K dynamically from `sms`.
        let (_, _, _, _, _, triton_splits_small) =
            linear::select_triton_block_linear_schedule(1, 32, 1024, 5120, 64);
        let (_, _, _, _, _, triton_splits_wide) =
            linear::select_triton_block_linear_schedule(1, 32, 1024, 5120, 148);
        assert!(triton_splits_wide >= triton_splits_small && triton_splits_small >= 1);

        let (_, _, _, _, _, bf16_head_splits) =
            linear::select_bf16_linear_schedule(64, 129_280, 5120, 148);
        assert_eq!(bf16_head_splits, 1);
        let (_, _, _, _, _, bf16_gate_splits) =
            linear::select_bf16_linear_schedule(16, 384, 5120, 148);
        assert!(bf16_gate_splits > 1);
    }

    #[test]
    fn lamport_publish_rows_scale_with_device_sms_and_ring_capacity() {
        // At 148 SMs (4 ranks): 1-shot cluster ceiling is 148 / 2 = 74 rows (ring holds 102).
        assert!(lamport_publish_rows_fit(74, 4, 148));
        assert!(!lamport_publish_rows_fit(75, 4, 148));
        // Higher-SM devices are not artificially capped at 76: 160 SMs serves up to 80 rows.
        assert!(lamport_publish_rows_fit(80, 4, 160));
        assert!(!lamport_publish_rows_fit(81, 4, 160));
        // Ring per-rank lane capacity still bounds 8-rank groups (4 MiB / 8 / 10240 = 51 rows).
        assert!(lamport_publish_rows_fit(51, 8, 160));
        assert!(!lamport_publish_rows_fit(52, 8, 160));
        // Arrival stride bounds very wide SM counts (256 / 2 = 128, still capped by 102 ring rows).
        assert!(lamport_publish_rows_fit(102, 4, 512));
        assert!(!lamport_publish_rows_fit(103, 4, 512));
        assert!(!lamport_publish_rows_fit(0, 4, 148));
    }

    #[test]
    fn grouping_tile_derives_from_held_experts() {
        // 384 held experts: threshold is 384 * 16 = 6144 routes.
        assert_eq!(Grouping::new(6144, 384).tile, 16);
        assert_eq!(Grouping::new(6145, 384).tile, 32);
        // Smaller expert partition scales proportionally (e.g. 96 held experts -> 1536 routes).
        assert_eq!(Grouping::new(1536, 96).tile, 16);
        assert_eq!(Grouping::new(1537, 96).tile, 32);
    }

    #[test]
    fn capability_predicates_distinguish_tcgen05_sm10x_from_portable_sm100_plus() -> Result<()> {
        use hlse::base::test_objects::{self, Dispatcher};
        use hlse::compute::Properties;
        use hlse::interface::{Interface, output};
        use hlse::objects::Device;

        struct CapDevice(u32, u32, u32);
        impl Dispatcher for CapDevice {
            fn call(
                &mut self,
                _handle: u32,
                interface: &str,
                method: u32,
                _input: &[u8],
            ) -> Result<Vec<u8>> {
                match (
                    interface,
                    <dyn Device as Interface>::METHODS
                        .get(method as usize)
                        .copied(),
                ) {
                    ("Device", Some("properties")) => output(&Properties {
                        capability: (self.0, self.1),
                        multiprocessors: self.2,
                        memory_bandwidth: 0,
                        bf16_throughput: None,
                        nvfp4_throughput: None,
                    }),
                    other => Err(hlse::Error::new(format!("unexpected call {other:?}"))),
                }
            }

            fn startup(&mut self, interface: &str) -> Result<u32> {
                match interface {
                    "Device" => Ok(u32::MAX),
                    other => Err(hlse::Error::new(format!("unexpected startup {other}"))),
                }
            }
        }

        for (major, minor, sms, expected_tcgen05, expected_at_least_10) in [
            (9, 0, 132, false, false),
            (10, 0, 148, true, true),
            (10, 3, 160, true, true),
            (11, 0, 192, false, true),
            (12, 0, 224, false, true),
        ] {
            let (_, tcgen05) = test_objects::scope(
                Box::new(CapDevice(major, minor, sms)),
                supports_tcgen05_sm10x,
            );
            assert_eq!(tcgen05?, expected_tcgen05);

            let (_, portable) = test_objects::scope(Box::new(CapDevice(major, minor, sms)), || {
                capability_at_least(10, 0)
            });
            assert_eq!(portable?, expected_at_least_10);
        }
        Ok(())
    }
}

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
    (@type $lifetime:lifetime, float) => { f32 };
    (@type $lifetime:lifetime, integer) => { usize };

    (@arg read, $value:expr) => { hlse::compute::Arg::Read($value) };
    (@arg bound, $value:expr) => { hlse::compute::Arg::read_bound($value) };
    (@arg write, $value:expr) => { hlse::compute::Arg::Write(&mut *$value) };
    (@arg float, $value:expr) => { hlse::compute::Arg::from($value) };
    (@arg integer, $value:expr) => { hlse::compute::Arg::from($value) };

    (@from read, $value:ident) => { $value.read()? };
    (@from bound, $value:ident) => { $value.bound()? };
    (@from write, $value:ident) => { $value.write()? };
    (@from float, $value:ident) => { $value.float()? };
    (@from integer, $value:ident) => { $value.integer()? };
}

pub mod attention;
pub mod attn_overlap;
pub mod dspark;
pub mod engram;
pub mod hyper;
pub mod indexer;
pub mod kv;
pub mod linear;
pub mod moe;
pub mod rope;
pub mod router;
pub mod shared;

pub use attention::*;
pub use attn_overlap::*;
pub use dspark::*;
pub use engram::*;
pub use hyper::*;
pub use indexer::*;
pub use kv::*;
pub use linear::*;
pub use moe::*;
pub use rope::*;
pub use router::*;
pub use shared::*;

/// Self-authored Blackwell `sm_100a` CUDA C++ / `tcgen05` Sparse Attention cubins.
pub(super) const ATTEND_SM100: Source = Source::Cuda {
    files: &[
        hlse::kernel_file!("attend_sm100_build.py", "attend_sm100_build.py"),
        hlse::kernel_file!("attend_sm100.cu", "attend_sm100.cu"),
    ],
    module: "attend_sm100_build",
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
        // after its wait the build verifies, and the header it includes.
        hlse::kernel_file!("block_linear_sm100.cu", "block_linear_sm100.cu"),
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
        hlse::kernel_file!("overlap_launch.cuh", "overlap_launch.cuh"),
    ],
    module: "hc_spread_overlap_build",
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
        hlse::kernel_file!("lamport_rings.cuh", "lamport_rings.cuh"),
    ],
    module: "hc_allreduce_lamport_build",
};

/// Multiprocessor count of the active device, queried from its runtime properties.
///
/// Used by launch geometry that fills the machine's slots rather than a fixed program count,
/// and by kernels whose programs wait on a predecessor only as late as their inputs require.
pub(super) fn device_sms() -> Result<usize> {
    Ok(usize::try_from(compute::properties()?.multiprocessors)
        .unwrap_or(1)
        .max(1))
}

/// Whether the active device supports Blackwell (`sm_100+`) `tcgen05` kernels.
pub(super) fn is_sm100() -> Result<bool> {
    Ok(compute::properties()?.capability >= (10, 0))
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
    moe::register();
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

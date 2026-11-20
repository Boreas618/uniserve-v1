//! The operators DeepSeek-V4.1 computes beyond the base's, organized by domain submodule:
//! - [`linear`]: quantization, block-scaled MXFP8 and BF16 linear projections, bounded SwiGLU;
//! - [`moe`]: routing, route alignment, packed FP4/FP8 routed experts, shared expert combine;
//! - [`hyper`]: Sinkhorn hyper-connection stream spread, reduce, post, expand, fused norm-quant;
//! - [`rope`]: rotary head transforms and fused Q/KV normalization + commit;
//! - [`kv`]: compact 16-plane context descriptors (`SourceRows`, `Place`), commit, compression;
//! - [`indexer`]: two-level 128K sparse indexer scoring and exact radix / block-max top-k;
//! - [`attention`]: sliding-window + sparse compressed NVFP4/MXFP8 attention;
//! - [`engram`]: n-gram hashing, lookup, and signed-sqrt stream gating;
//! - [`dspark`]: DSpark 3-layer speculative drafting and distributed local-top-1 argmax.
//!
//! Each submodule declares its operators and kernels and registers them via [`register`].

use uniserve::compute::{self, Arg, Constant, File, Grid, Source, Value};
use uniserve::tensor::{DType, Tensor};
use uniserve::{Error, Result};

/// Declares an operator of named fields, in the order its kernel reads them: `read`
/// (`&Tensor`), `write` (`&mut Tensor`), `float` (`f32`) and `integer` (`usize`).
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

        impl uniserve::kernel::Op for $op {
            const NAME: &'static str = $name;
            type Args<'a> = $args<'a>;

            fn arguments<'a>(arguments: &'a mut $args<'_>) -> Vec<uniserve::compute::Arg<'a>> {
                vec![$(operator!(@arg $kind, arguments.$field)),*]
            }

            fn from_arguments<'a>(arguments: Vec<uniserve::compute::Arg<'a>>) -> uniserve::Result<$args<'a>> {
                let [$($field),*] = uniserve::kernel::listed(Self::NAME, arguments)?;
                Ok($args {
                    $($field: operator!(@from $kind, $field),)*
                })
            }
        }
    };

    (@type $lifetime:lifetime, read) => { &$lifetime uniserve::tensor::Tensor };
    (@type $lifetime:lifetime, write) => { &$lifetime mut uniserve::tensor::Tensor };
    (@type $lifetime:lifetime, float) => { f32 };
    (@type $lifetime:lifetime, integer) => { usize };

    (@arg read, $value:expr) => { uniserve::compute::Arg::Read($value) };
    (@arg write, $value:expr) => { uniserve::compute::Arg::Write(&mut *$value) };
    (@arg float, $value:expr) => { uniserve::compute::Arg::Float($value) };
    (@arg integer, $value:expr) => { uniserve::compute::Arg::Integer($value) };

    (@from read, $value:ident) => { $value.read()? };
    (@from write, $value:ident) => { $value.write()? };
    (@from float, $value:ident) => { $value.float()? };
    (@from integer, $value:ident) => { $value.integer()? };
}

pub mod attention;
pub mod dspark;
pub mod engram;
pub mod hyper;
pub mod indexer;
pub mod kv;
pub mod linear;
pub mod moe;
pub mod rope;

pub use attention::*;
pub use dspark::*;
pub use engram::*;
pub use hyper::*;
pub use indexer::*;
pub use kv::*;
pub use linear::*;
pub use moe::*;
pub use rope::*;

/// The programs' source, `deepseek_v41.py`.
const TEXT: &str = include_str!("../deepseek_v41.py");

/// Self-authored Blackwell `sm_100a` CUDA C++ / `tcgen05` Sparse Attention cubins.
pub(super) const ATTEND_SM100: Source = Source::Cuda {
    files: &[
        File {
            path: "attend_sm100_build.py",
            text: include_str!("../attend_sm100_build.py"),
        },
        File {
            path: "attend_sm100.cu",
            text: include_str!("../attend_sm100.cu"),
        },
    ],
    module: "attend_sm100_build",
};

/// Self-authored Blackwell `sm_100a` CUDA C++ / `tcgen05` HC, RoPE, and quant cubins.
pub(super) const HC_ROPE_QUANT_SM100: Source = Source::Cuda {
    files: &[
        File {
            path: "hc_rope_quant_sm100_build.py",
            text: include_str!("../hc_rope_quant_sm100_build.py"),
        },
        File {
            path: "hc_rope_quant_sm100.cu",
            text: include_str!("../hc_rope_quant_sm100.cu"),
        },
    ],
    module: "hc_rope_quant_sm100_build",
};

/// The streaming multiprocessors of the device the deployment serves on (a GB200's), which a
/// launch of few output tiles splits its depth to fill.
pub(super) const DEVICE_SMS: usize = 152;

/// The programs a product of few rows aims at: twice the device's multiprocessors.
pub(super) const LINEAR_PROGRAMS: usize = 2 * DEVICE_SMS;

/// The programs, each the function of its operator's name in a module of that name: one source,
/// the file named for each.
const PROGRAMS: [&str; 37] = [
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
    "hc_expand",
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
    "dspark_markov_argmax",
    "dspark_pack_drafts",
    "dspark_pop_draft",
];

/// The file of every program's module, `<program>.py`, each holding the whole source.
const FILES: [File; 37] = [
    File {
        path: "block_linear.py",
        text: TEXT,
    },
    File {
        path: "bf16_linear.py",
        text: TEXT,
    },
    File {
        path: "linear_sum.py",
        text: TEXT,
    },
    File {
        path: "swiglu_quant.py",
        text: TEXT,
    },
    File {
        path: "route.py",
        text: TEXT,
    },
    File {
        path: "align.py",
        text: TEXT,
    },
    File {
        path: "quantize.py",
        text: TEXT,
    },
    File {
        path: "expert_gemm.py",
        text: TEXT,
    },
    File {
        path: "expert_act_quant.py",
        text: TEXT,
    },
    File {
        path: "combine.py",
        text: TEXT,
    },
    File {
        path: "hc_mix.py",
        text: TEXT,
    },
    File {
        path: "hc_mix_weights.py",
        text: TEXT,
    },
    File {
        path: "hc_reduce.py",
        text: TEXT,
    },
    File {
        path: "hc_post.py",
        text: TEXT,
    },
    File {
        path: "hc_expand.py",
        text: TEXT,
    },
    File {
        path: "rope_heads.py",
        text: TEXT,
    },
    File {
        path: "rope_heads_index.py",
        text: TEXT,
    },
    File {
        path: "split_q_kv_norm.py",
        text: TEXT,
    },
    File {
        path: "compress.py",
        text: TEXT,
    },
    File {
        path: "index_score_full.py",
        text: TEXT,
    },
    File {
        path: "select_topk_full.py",
        text: TEXT,
    },
    File {
        path: "select_candidate_blocks.py",
        text: TEXT,
    },
    File {
        path: "index_score_candidates.py",
        text: TEXT,
    },
    File {
        path: "select_topk_candidates.py",
        text: TEXT,
    },
    File {
        path: "attend.py",
        text: TEXT,
    },
    File {
        path: "attend_sum.py",
        text: TEXT,
    },
    File {
        path: "commit.py",
        text: TEXT,
    },
    File {
        path: "engram_hash.py",
        text: TEXT,
    },
    File {
        path: "engram_lookup.py",
        text: TEXT,
    },
    File {
        path: "engram_gate.py",
        text: TEXT,
    },
    File {
        path: "stream_mean_cat.py",
        text: TEXT,
    },
    File {
        path: "dspark_write_context.py",
        text: TEXT,
    },
    File {
        path: "dspark_build_block.py",
        text: TEXT,
    },
    File {
        path: "dspark_attend.py",
        text: TEXT,
    },
    File {
        path: "dspark_markov_argmax.py",
        text: TEXT,
    },
    File {
        path: "dspark_pack_drafts.py",
        text: TEXT,
    },
    File {
        path: "dspark_pop_draft.py",
        text: TEXT,
    },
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
        DType::U8 => "*u8",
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
                compiled.push((
                    name,
                    Value::Type {
                        name: "i64",
                        aligned: value % 16 == 0,
                    },
                ));
                arguments.push(Arg::Integer(value));
            }
            Param::Float(name, value) => {
                compiled.push((
                    name,
                    Value::Type {
                        name: "fp32",
                        aligned: false,
                    },
                ));
                arguments.push(Arg::Float(value));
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
    engram::register();
    dspark::register();
}

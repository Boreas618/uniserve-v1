//! `dense_attention`'s kernels: an FP32 module and FlashAttention-4's forward pass.
//!
//! The FP32 module (`f32/`) is the attention of the audio encoder and the sparse compression
//! branch, which hold their activations in FP32: per query tile, cuBLASLt computes the scores,
//! a kernel masks them and writes the row-normalized weights, and cuBLASLt computes their product
//! with the values, every accumulation in FP32. It is registered at `f32`.
//!
//! FlashAttention-4's Blackwell forward pass (`fa4/`) serves BF16 and F16 packed sequences named
//! by the two offset tables, at the head widths its SM100 kernel compiles (whole groups of eight
//! up to 128), with no window; its tile, query stages and tile scheduler are its tuning data's
//! (`fa4/forward.toml`). It is registered at `bf16` and `f16`.

use std::ffi::{c_char, c_void};

use ops::attention::{DenseArgs, DenseAttention};
use ops::compute::{self, Arg, File, Source};
use ops::{Error, Kernel, LaunchGrid, Registry, Result, abi};
use tensor::DType;

use super::{check_vector_alignment, head_stride, pointer, pointer_mut, row_stride, to_i64};

const NAME: &str = "dense_attention";

/// The FP32 module: cuBLASLt's products and a masking softmax kernel (`f32/build.py`).
const FP32: Source = Source::Cuda {
    files: &[
        File {
            path: "build.py",
            text: include_str!("../../../../packages/kernels/builtin-kernels/kernels/attention/f32/build.py"),
        },
        File {
            path: "dense.cu",
            text: include_str!("../../../../packages/kernels/builtin-kernels/kernels/attention/f32/dense.cu"),
        },
    ],
    module: "build",
};

/// FlashAttention-4's forward pass, constructed with the tuned configuration and exported to C
/// beside this source's entry (`fa4/build.py`).
const FA4: Source = Source::CuteDsl {
    files: &[
        File {
            path: "build.py",
            text: include_str!("../../../../packages/kernels/builtin-kernels/kernels/attention/fa4/build.py"),
        },
        File {
            path: "fa4.py",
            text: include_str!("../../../../packages/kernels/builtin-kernels/kernels/attention/fa4/fa4.py"),
        },
        File {
            path: "entry.cpp",
            text: include_str!("../../../../packages/kernels/builtin-kernels/kernels/attention/fa4/entry.cpp"),
        },
        File {
            path: "forward.toml",
            text: include_str!("../../../../packages/kernels/builtin-kernels/kernels/attention/fa4/forward.toml"),
        },
    ],
    module: "build",
};

pub(super) fn register(registry: &mut Registry) {
    registry.kernel::<DenseAttention, _>(crate::PACKAGE, "f32", DenseFp32);
    for dtype in [DType::BF16, DType::F16] {
        registry.kernel::<DenseAttention, _>(crate::PACKAGE, abi::name(dtype), DenseFa4);
    }
}

/// The mask a module is compiled for, as the FP32 module's definition names it
/// (`uniserve_mask` in `uniserve_dense_attention.h`; `UNISERVE_MASK_CAUSAL`).
#[repr(i32)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Mask {
    /// A query at place `i` of its sequence sees the keys `0 ..= i` of it (and, with a window,
    /// `i − window_left ..= i`).
    Causal = 1,
    /// Every query sees every key of its sequence.
    Dense = 0,
}

impl std::fmt::Display for Mask {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(match self {
            Self::Causal => "causal",
            Self::Dense => "dense",
        })
    }
}

/// The call structure a native module's entry receives, declared to it as
/// `uniserve_dense_attention_call` (`uniserve_dense_attention.h`, generated with its layout
/// asserted: `crate::headers`).
///
/// Every pointer is a device address. `cu_seq_lens_q` and `cu_seq_lens_k` are the two offset
/// tables the scheduler writes, read on the device, so an entry never copies them to the host and
/// a captured call stays capturable.
#[repr(C)]
#[derive(Debug, ops::abi::Layout)]
pub(crate) struct DenseCall {
    /// `[q_tokens, q_heads, head_dim]` output.
    pub out: *mut c_void,
    /// `[q_tokens, q_heads, head_dim]` queries.
    pub query: *const c_void,
    /// `[kv_tokens, kv_heads, head_dim]` keys.
    pub key: *const c_void,
    /// `[kv_tokens, kv_heads, head_dim]` values.
    pub value: *const c_void,
    /// `[batch + 1]` i32 query offsets; null for one sequence.
    pub cu_seq_lens_q: *const i32,
    /// `[batch + 1]` i32 key offsets; null for one sequence.
    pub cu_seq_lens_k: *const i32,
    /// Sequences in the call.
    pub batch: i64,
    /// Packed query rows.
    pub q_tokens: i64,
    /// Packed key rows.
    pub kv_tokens: i64,
    /// Rows of the longest query sequence: the module pads to at least this.
    pub max_q_len: i64,
    /// Query heads.
    pub q_heads: i64,
    /// Key/value heads.
    pub kv_heads: i64,
    /// Elements per head.
    pub head_dim: i64,
    /// Elements between consecutive query rows.
    pub q_stride_tokens: i64,
    /// Elements between consecutive query heads.
    pub q_stride_heads: i64,
    /// Elements between consecutive key rows.
    pub kv_stride_tokens: i64,
    /// Elements between consecutive key heads.
    pub kv_stride_heads: i64,
    /// Elements between consecutive output rows.
    pub o_stride_tokens: i64,
    /// Elements between consecutive output heads.
    pub o_stride_heads: i64,
    /// The softmax scale.
    pub scale: f64,
    /// Inclusive history window; -1 for none.
    pub window_left: i64,
    /// 1 when the causal mask applies.
    pub causal: i64,
    /// `DType`'s ABI number of the queries.
    pub dtype_query: i64,
    /// `DType`'s ABI number of the keys and values.
    pub dtype_key_value: i64,
    /// `DType`'s ABI number of the output.
    pub dtype_output: i64,
    /// The entry's message on a nonzero return.
    pub error: [c_char; abi::MESSAGE],
}

impl ops::NativeCall for DenseCall {
    fn message(&self) -> Option<&str> {
        abi::message(&self.error)
    }
}

/// Checks the operator's own conditions on a call and returns its call structure: the shapes, the
/// element types, the heads, the offsets (both or neither, `[batch + 1]` u32 each), the mask and
/// the scale.
fn call(args: &DenseArgs) -> Result<DenseCall> {
    args.query.require_rank(NAME, 3)?;
    let (q_tokens, q_heads, head_dim) = (args.query.dim(0), args.query.dim(1), args.query.dim(2));
    args.query.require_row(NAME, args.query.dtype, head_dim)?;
    args.key.require_rank(NAME, 3)?;
    args.key.require_row(NAME, args.key.dtype, head_dim)?;
    args.value.require_rank(NAME, 3)?;
    args.value.require_row(NAME, args.key.dtype, head_dim)?;
    args.out.require_rank(NAME, 3)?;
    args.out.require_row(NAME, args.out.dtype, head_dim)?;

    let (kv_tokens, kv_heads) = (args.key.dim(0), args.key.dim(1));
    if q_tokens == 0 || kv_tokens == 0 {
        return Err(Error::argument(
            NAME,
            "a call attends from at least one query row to at least one key row",
        ));
    }
    if kv_heads == 0 || !q_heads.is_multiple_of(kv_heads) {
        return Err(Error::argument(
            NAME,
            format!("{q_heads} query heads do not divide over {kv_heads} key heads"),
        ));
    }
    if args.key.dims() != args.value.dims() {
        return Err(Error::argument(
            NAME,
            format!(
                "keys and values take one shape, found {:?} and {:?}",
                args.key.dims(),
                args.value.dims()
            ),
        ));
    }
    if args.out.dims() != args.query.dims() {
        return Err(Error::argument(
            NAME,
            format!(
                "the output takes the query's shape {:?}, found {:?}",
                args.query.dims(),
                args.out.dims()
            ),
        ));
    }

    // Two given tables are `[batch + 1]` u32 of one length; their values are the scheduler's,
    // and the two need not end at the same row. Both absent is one sequence: for a
    // cross-attention, a query range wider than the key range.
    let batch = match (&args.cu_seq_lens_q, &args.cu_seq_lens_k) {
        (None, None) => 1,
        (Some(queries), Some(keys)) => {
            let batch = queries
                .dims()
                .first()
                .map_or(0, |&entries| entries as u64)
                .saturating_sub(1);
            if batch == 0 {
                return Err(Error::argument(
                    NAME,
                    "expected at least one sequence: cu_seq_lens_q holds batch + 1 offsets",
                ));
            }
            for (name, view) in [("cu_seq_lens_q", queries), ("cu_seq_lens_k", keys)] {
                view.require_shape(NAME, &[batch + 1])?;
                if view.dtype != DType::U32 {
                    return Err(Error::argument(
                        NAME,
                        format!("expected u32 {name}, found {}", abi::name(view.dtype)),
                    ));
                }
            }
            batch
        }
        _ => {
            return Err(Error::argument(
                NAME,
                "the two sequence offsets are given together or both absent; one alone defines no \
                 sequence layout",
            ));
        }
    };

    if args.window_left >= 0 && !args.causal {
        return Err(Error::argument(
            NAME,
            "a history window is expressible only with the causal mask",
        ));
    }
    if !args.scale.is_finite() || args.scale == 0.0 {
        return Err(Error::argument(
            NAME,
            format!("expected a finite nonzero scale, found {}", args.scale),
        ));
    }

    Ok(DenseCall {
        out: pointer_mut(&args.out),
        query: pointer(&args.query),
        key: pointer(&args.key),
        value: pointer(&args.value),
        cu_seq_lens_q: args
            .cu_seq_lens_q
            .as_ref()
            .map_or(std::ptr::null(), pointer),
        cu_seq_lens_k: args
            .cu_seq_lens_k
            .as_ref()
            .map_or(std::ptr::null(), pointer),
        batch: to_i64(NAME, batch)?,
        q_tokens: to_i64(NAME, q_tokens)?,
        kv_tokens: to_i64(NAME, kv_tokens)?,
        // The longest row is known only from the offsets on the device unless the caller stated
        // it; the packed token count bounds it, and a module's schedule only pads.
        max_q_len: to_i64(NAME, args.longest.unwrap_or(q_tokens))?,
        q_heads: to_i64(NAME, q_heads)?,
        kv_heads: to_i64(NAME, kv_heads)?,
        head_dim: to_i64(NAME, head_dim)?,
        q_stride_tokens: to_i64(NAME, row_stride(&args.query))?,
        q_stride_heads: to_i64(NAME, head_stride(&args.query))?,
        kv_stride_tokens: to_i64(NAME, row_stride(&args.key))?,
        kv_stride_heads: to_i64(NAME, head_stride(&args.key))?,
        o_stride_tokens: to_i64(NAME, row_stride(&args.out))?,
        o_stride_heads: to_i64(NAME, head_stride(&args.out))?,
        scale: f64::from(args.scale),
        window_left: i64::from(args.window_left),
        causal: i64::from(args.causal),
        dtype_query: abi::code(args.query.dtype)?,
        dtype_key_value: abi::code(args.key.dtype)?,
        dtype_output: abi::code(args.out.dtype)?,
        error: [0; abi::MESSAGE],
    })
}

/// The mask a call computes.
fn mask(args: &DenseArgs) -> Mask {
    if args.causal {
        Mask::Causal
    } else {
        Mask::Dense
    }
}

/// `dense_attention` in FP32: cuBLASLt's products and a masking softmax kernel, for FP32 queries,
/// keys, values and output. The mask and whether the call carries offsets are compiled in; the
/// window is a bound the call carries.
struct DenseFp32;

impl Kernel<DenseAttention> for DenseFp32 {
    fn launch(&self, args: DenseArgs) -> Result<()> {
        let mut call = call(&args)?;
        for (name, dtype) in [
            ("query", args.query.dtype),
            ("key", args.key.dtype),
            ("out", args.out.dtype),
        ] {
            if dtype != DType::F32 {
                return Err(Error::argument(
                    NAME,
                    format!(
                        "the FP32 module reads and writes F32; the {name} is {}",
                        abi::name(dtype)
                    ),
                ));
            }
        }

        let module = compute::module(
            &FP32,
            &[
                ("mask", mask(&args).to_string().into()),
                ("sequences", args.cu_seq_lens_q.is_some().into()),
            ],
        )?;
        compute::launch(
            &module,
            LaunchGrid::linear(1)?,
            &mut [Arg::Native(&mut call)],
        )
    }
}

/// `dense_attention` on FlashAttention-4's forward pass: BF16 or F16 packed sequences named by
/// their offsets, one element type for every operand, head widths in whole groups of eight up to
/// 128, no window.
struct DenseFa4;

impl Kernel<DenseAttention> for DenseFa4 {
    fn launch(&self, args: DenseArgs) -> Result<()> {
        let mut call = call(&args)?;
        let dtype = args.query.dtype;
        if args.key.dtype != dtype || args.out.dtype != dtype {
            return Err(Error::argument(
                NAME,
                "FlashAttention-4's pass reads and writes one element type for query, key, value \
                 and output",
            ));
        }
        let head_dim = args.query.last();
        if !head_dim.is_multiple_of(8) || !(8..=128).contains(&head_dim) {
            return Err(Error::argument(
                NAME,
                format!(
                    "FlashAttention-4's SM100 pass compiles head widths in whole groups of eight up \
                     to 128, not {head_dim}"
                ),
            ));
        }
        if args.cu_seq_lens_q.is_none() {
            return Err(Error::argument(
                NAME,
                "FlashAttention-4's pass reads the sequences' offsets, and the call carries none",
            ));
        }
        if args.window_left >= 0 {
            return Err(Error::argument(
                NAME,
                "FlashAttention-4's pass is compiled without an attention window",
            ));
        }
        for (name, view) in [
            ("query", &args.query),
            ("key", &args.key),
            ("value", &args.value),
            ("out", &args.out),
        ] {
            check_vector_alignment(NAME, name, view)?;
        }

        let module = compute::module(
            &FA4,
            &[
                ("dtype", abi::name(dtype).into()),
                ("head_dim", head_dim.into()),
                ("q_heads", args.query.dim(1).into()),
                ("kv_heads", args.key.dim(1).into()),
                ("mask", mask(&args).to_string().into()),
            ],
        )?;
        compute::launch(
            &module,
            LaunchGrid::linear(1)?,
            &mut [Arg::Native(&mut call)],
        )
    }
}

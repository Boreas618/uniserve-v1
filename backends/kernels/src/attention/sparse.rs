//! `sparse_attention`'s kernel: one implementation over three modules, the one written for the
//! architecture the generation compiles for.
//!
//! - **tcgen05** (`tcgen05/`), data-center Blackwell: FastVideo's block-sparse forward pass, its
//!   pinned source patched for an odd number of query tiles; BF16, a head of 128, a block of 64 or
//!   128 compiled in, the softmax normalizer when the call asks for it;
//! - **wgmma** (`wgmma/`), Hopper: this source's warpgroup-pipelined SM90a pass; BF16, a head of
//!   128, a block of 128, no normalizer;
//! - **FlashInfer** (`flashinfer/`), SM120: FlashInfer's CuTe DSL pass; BF16 or F16, a head of
//!   128, a block of 64, with the normalizer.
//!
//! Each module owns the whole host side of its launch — its tensor maps over the strided `[rows,
//! heads, head_dim]` views, the shared-memory size, the cluster launch — and is passed
//! [`SparseCall`]. A generation whose build names no GPU target (one that only keys a meta
//! forward's modules) keys the tcgen05 module, the serving devices' architecture.

use std::ffi::{c_char, c_void};

use ops::attention::{SparseArgs, SparseAttention};
use ops::compute::{self, Arg, File, Source, Value};
use ops::{Error, Kernel, LaunchGrid, Registry, Result, abi};
use tensor::DType;

use super::{check_vector_alignment, head_stride, pointer, pointer_mut, row_stride, to_i64};

const NAME: &str = "sparse_attention";

/// FastVideo's Blackwell pass with this source's entry and patch (`tcgen05/build.py`).
const TCGEN05: Source = Source::Cuda {
    files: &[
        File {
            path: "build.py",
            text: include_str!("../../../../packages/kernels/builtin-kernels/kernels/attention/tcgen05/build.py"),
        },
        File {
            path: "attention.cu",
            text: include_str!("../../../../packages/kernels/builtin-kernels/kernels/attention/tcgen05/attention.cu"),
        },
        File {
            path: "unpaired-tile.patch",
            text: include_str!("../../../../packages/kernels/builtin-kernels/kernels/attention/tcgen05/unpaired-tile.patch"),
        },
    ],
    module: "build",
};

/// The SM90a warpgroup-pipelined pass (`wgmma/build.py`).
const WGMMA: Source = Source::Cuda {
    files: &[
        File {
            path: "build.py",
            text: include_str!("wgmma/build.py"),
        },
        File {
            path: "attention.cu",
            text: include_str!("wgmma/attention.cu"),
        },
        File {
            path: "block_sparse_sm90a.cuh",
            text: include_str!("wgmma/block_sparse_sm90a.cuh"),
        },
    ],
    module: "build",
};

/// FlashInfer's SM120 CuTe DSL pass (`flashinfer/build.py`).
const FLASHINFER: Source = Source::CuteDsl {
    files: &[
        File {
            path: "build.py",
            text: include_str!("flashinfer/build.py"),
        },
        File {
            path: "bsa_sm120.py",
            text: include_str!("flashinfer/bsa_sm120.py"),
        },
        File {
            path: "entry.cpp",
            text: include_str!("flashinfer/entry.cpp"),
        },
    ],
    module: "build",
};

/// The head width every module's kernel is compiled for.
const HEAD_DIM: u64 = 128;

pub(super) fn register(registry: &mut Registry) {
    registry.kernel::<SparseAttention, _>(crate::PACKAGE, "", Sparse);
}

/// The call structure a module's entry receives, declared to it as
/// `uniserve_sparse_attention_call` (`uniserve_sparse_attention.h`, generated with its layout
/// asserted: `crate::headers`).
///
/// One block-sparse attention launch over selected key blocks: rows are whole tiles of the
/// module's block, so a call whose rows do not divide it is refused.
#[repr(C)]
#[derive(Debug, ops::abi::Layout)]
pub(crate) struct SparseCall {
    /// `[query_rows, heads, head_dim]` queries.
    pub query: *const c_void,
    /// `[key_rows, heads, head_dim]` keys.
    pub key: *const c_void,
    /// `[key_rows, heads, head_dim]` values.
    pub value: *const c_void,
    /// `[query_rows, heads, head_dim]` output.
    pub out: *mut c_void,
    /// `[heads, query_rows]` f32 normalizer, or null when the call writes none.
    pub lse: *mut c_void,
    /// `[heads, query_tiles, selected]` u32 key-block ids.
    pub indices: *const c_void,
    /// `[heads, query_tiles]` u32 read counts.
    pub counts: *const c_void,
    /// `[key_blocks]` u32 valid rows of each block.
    pub valid: *const c_void,
    /// Heads of the call.
    pub heads: i64,
    /// Query rows: whole tiles.
    pub query_rows: i64,
    /// Key rows: whole blocks.
    pub key_rows: i64,
    /// Elements between consecutive query rows.
    pub q_row_stride: i64,
    /// Elements between consecutive query heads.
    pub q_head_stride: i64,
    /// Elements between consecutive output rows.
    pub o_row_stride: i64,
    /// Elements between consecutive output heads.
    pub o_head_stride: i64,
    /// Elements between consecutive key rows.
    pub k_row_stride: i64,
    /// Elements between consecutive key heads.
    pub k_head_stride: i64,
    /// Elements between consecutive value rows.
    pub v_row_stride: i64,
    /// Elements between consecutive value heads.
    pub v_head_stride: i64,
    /// The widest selection a query tile has: the `indices` last extent.
    pub selected: i64,
    /// Elements per head.
    pub head_dim: i64,
    /// `DType`'s ABI number of the queries, keys and values.
    pub dtype: i64,
    /// `DType`'s ABI number of the output.
    pub output_dtype: i64,
    /// The softmax scale.
    pub scale: f32,
    /// The entry's message on a nonzero return.
    pub error: [c_char; abi::MESSAGE],
}

impl ops::NativeCall for SparseCall {
    fn message(&self) -> Option<&str> {
        abi::message(&self.error)
    }
}

/// Checks the operator's own conditions on a call and returns its call structure: whole tiles
/// of the call's block, one head shape for every operand, the selection's u32 tables of their
/// extents, a normalizer of `[heads, query_rows]` f32 when the call writes one, a positive
/// scale, and the sixteen-byte operands the modules' tensor maps address.
fn call(args: &SparseArgs) -> Result<SparseCall> {
    let block = u64::from(args.block);
    args.query.require_rank(NAME, 3)?;
    let (query_rows, heads, head_dim) = (args.query.dim(0), args.query.dim(1), args.query.dim(2));
    args.query.require_row(NAME, args.query.dtype, head_dim)?;
    let key_rows = args.key.dim(0);
    if query_rows == 0 || key_rows == 0 || heads == 0 {
        return Err(Error::argument(
            NAME,
            "a call reads at least one head, one query tile and one key block",
        ));
    }
    // Tiles are whole: a partial tile is the caller's padding, addressed by `valid`.
    if block == 0 || !query_rows.is_multiple_of(block) || !key_rows.is_multiple_of(block) {
        return Err(Error::argument(
            NAME,
            format!(
                "query rows ({query_rows}) and key rows ({key_rows}) must be whole {block}-row tiles"
            ),
        ));
    }
    for (name, view) in [("key", &args.key), ("value", &args.value)] {
        view.require_rank(NAME, 3)?;
        view.require_row(NAME, args.query.dtype, head_dim)?;
        if view.dim(1) != heads || view.dim(0) != key_rows {
            return Err(Error::argument(
                NAME,
                format!(
                    "expected {name} of shape [{key_rows}, {heads}, {head_dim}], found {:?}",
                    view.dims()
                ),
            ));
        }
    }
    args.out
        .require_shape(NAME, &[query_rows, heads, head_dim])?;
    args.out.require_row(NAME, args.out.dtype, head_dim)?;
    if args.out.ptr == args.query.ptr
        || args.out.ptr == args.key.ptr
        || args.out.ptr == args.value.ptr
    {
        return Err(Error::argument(
            NAME,
            "the output must not alias the query, key or value",
        ));
    }

    // The selection's tables: one 32-bit unsigned entry each, contiguous, read on the device.
    let query_tiles = query_rows / block;
    args.indices.require_rank(NAME, 3)?;
    if args.indices.dtype != DType::U32
        || args.indices.dim(0) != heads
        || args.indices.dim(1) != query_tiles
        || args.indices.dim(2) == 0
    {
        return Err(Error::argument(
            NAME,
            format!(
                "expected u32 indices [{heads}, {query_tiles}, selected] with selected > 0, found \
                 {} {:?}",
                abi::name(args.indices.dtype),
                args.indices.dims()
            ),
        ));
    }
    for (name, view, dims) in [
        ("counts", &args.counts, vec![heads, query_tiles]),
        ("valid sizes", &args.valid, vec![key_rows / block]),
    ] {
        view.require_shape(NAME, &dims)?;
        if view.dtype != DType::U32 {
            return Err(Error::argument(
                NAME,
                format!("expected u32 {name}, found {}", abi::name(view.dtype)),
            ));
        }
    }
    if let Some(lse) = &args.lse {
        lse.require_shape(NAME, &[heads, query_rows])?;
        if lse.dtype != DType::F32 {
            return Err(Error::argument(
                NAME,
                format!("expected an f32 normalizer, found {}", abi::name(lse.dtype)),
            ));
        }
    }
    if !args.scale.is_finite() || args.scale <= 0.0 {
        return Err(Error::argument(
            NAME,
            format!("expected a positive finite scale, found {}", args.scale),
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

    Ok(SparseCall {
        query: pointer(&args.query),
        key: pointer(&args.key),
        value: pointer(&args.value),
        out: pointer_mut(&args.out),
        lse: args.lse.as_ref().map_or(std::ptr::null_mut(), pointer_mut),
        indices: pointer(&args.indices),
        counts: pointer(&args.counts),
        valid: pointer(&args.valid),
        heads: to_i64(NAME, heads)?,
        query_rows: to_i64(NAME, query_rows)?,
        key_rows: to_i64(NAME, key_rows)?,
        q_row_stride: to_i64(NAME, row_stride(&args.query))?,
        q_head_stride: to_i64(NAME, head_stride(&args.query))?,
        o_row_stride: to_i64(NAME, row_stride(&args.out))?,
        o_head_stride: to_i64(NAME, head_stride(&args.out))?,
        k_row_stride: to_i64(NAME, row_stride(&args.key))?,
        k_head_stride: to_i64(NAME, head_stride(&args.key))?,
        v_row_stride: to_i64(NAME, row_stride(&args.value))?,
        v_head_stride: to_i64(NAME, head_stride(&args.value))?,
        selected: to_i64(NAME, args.indices.dim(2))?,
        head_dim: to_i64(NAME, head_dim)?,
        dtype: abi::code(args.query.dtype)?,
        output_dtype: abi::code(args.out.dtype)?,
        scale: args.scale,
        error: [0; abi::MESSAGE],
    })
}

/// The module of the target's architecture with its constants, or the refusal of a call it does
/// not compute.
fn module(args: &SparseArgs) -> Result<(&'static Source, Vec<(&'static str, Value)>)> {
    let head_dim = args.query.last();
    let dtype = args.query.dtype;
    let refuse = |module: &str, serves: &str| {
        Err(Error::argument(
            NAME,
            format!(
                "the {module} module serves {serves}; the call is {} with a head of {head_dim}, a \
                 block of {} and {} normalizer",
                abi::name(dtype),
                args.block,
                if args.lse.is_some() { "a" } else { "no" }
            ),
        ))
    };
    if head_dim != HEAD_DIM || args.out.dtype != dtype {
        return refuse(
            "every",
            "heads of 128 elements written in the queries' type",
        );
    }

    let facts = compute::target()?.map(|target| target.facts());
    match facts {
        Some(facts) if facts.warpgroup_mma => {
            if dtype != DType::BF16 || args.block != 128 || args.lse.is_some() {
                return refuse("SM90a", "BF16 blocks of 128 without a normalizer");
            }
            Ok((&WGMMA, Vec::new()))
        }
        Some(facts) if facts.families.iter().any(|family| family == "sm_120f") => {
            if !matches!(dtype, DType::BF16 | DType::F16) || args.block != 64 || args.lse.is_none()
            {
                return refuse("SM120", "BF16 or F16 blocks of 64 with the normalizer");
            }
            Ok((
                &FLASHINFER,
                vec![
                    ("dtype", abi::name(dtype).into()),
                    ("block", args.block.into()),
                    ("head_dim", head_dim.into()),
                ],
            ))
        }
        Some(facts) if !facts.tensor_memory => Err(Error::argument(
            NAME,
            format!(
                "no module of this kernel runs on {}",
                facts.families.join(", ")
            ),
        )),
        _ => {
            if dtype != DType::BF16 || !matches!(args.block, 64 | 128) {
                return refuse("tcgen05", "BF16 blocks of 64 or 128");
            }
            Ok((&TCGEN05, vec![("block", args.block.into())]))
        }
    }
}

/// `sparse_attention` on the module of the target's architecture.
struct Sparse;

impl Kernel<SparseAttention> for Sparse {
    fn launch(&self, args: SparseArgs) -> Result<()> {
        let mut call = call(&args)?;
        let (source, constants) = module(&args)?;
        let module = compute::module(source, &constants)?;
        compute::launch(
            &module,
            LaunchGrid::linear(1)?,
            &mut [Arg::Native(&mut call)],
        )
    }
}

//! Attention over an appended context: the write of a step's keys and values, paged attention,
//! and an indexer's scores and attention over the positions it selects.
//!
//! An attention layer keeps each position's keys and values, and an indexed layer the index key
//! of each group of positions, in fields of an appended context the model declares by name
//! ([`KEYS`], [`VALUES`], [`INDEX_KEYS`]). The base lends a field for the step through
//! [`context::pages`]: the layer's entries over the pool's blocks, the blocks each row of the
//! step holds, the rows' lengths, their spans of tokens and query counts, the slot each token
//! writes, and the kernel's workspace. These kernels compute on the lent tensors with the
//! modules they compile from the files of this package's `kernels/attention` directory, which
//! they name ([`kernel_file!`]) and never embed: the base knows none of these operators, an edit
//! of a program changes the modules of exactly the calls whose sources name it, and an edit of
//! a tactic here is a change of this package's module.
//!
//! ```text
//! s[i, j]   = scale · q[i, h] · k[j, g]          g = h / (q_heads / kv_heads)
//! p[i, j]   = exp(s[i, j] − max_j s[i, j])       over the keys j visible to query i
//! out[i, h] = Σ_j p[i, j] · v[j, g] / Σ_j p[i, j]
//! ```
//!
//! Every sum is formed in FP32 and the output is rounded once into the query's element type. A
//! query with no visible key is zeros, and so is a token of a row's span past the row's queries
//! in a step of one stride.
//!
//! **Tactics.** On a data-center Blackwell GPU (compute capability 10), the architecture
//! trtllm-gen's library compiles its kernels for, a cache of the queries' own 16-bit type at the
//! head widths and pages the library holds kernels for runs trtllm-gen's FMHA kernels: the
//! context kernels for bulk packed steps, the VarSeq generation kernels with multi-CTA KV split
//! for small-Q long-KV causal/windowed prefills, and the generation kernels for a step of one
//! stride. Every other cache (an E4M3 page with one scale per block, a dense page of another
//! type than the queries) runs this package's Triton programs, which widen each element to FP32 as
//! they read it.
//!
//! A deployment chooses the tactic of `paged_attention` ([`AttentionTactic`]): the default
//! selects as above, and [`register_paged_attention`] with [`AttentionTactic::Triton`] runs the
//! Triton programs for every cache, one program family on every GPU and cache type.
//! `staged_attention` keeps the selection above: its caller stages a verification's queries for
//! the trtllm-gen kernels (`rope_kv_stage`).

mod indexed;
mod kv_write;
mod paged;
mod rope_kv;
mod scatter;

use hlse::compute::Source;
use hlse::context::Pages;
use hlse::tensor::{DType, Tensor};
use hlse::{Error, Result, kernel_file, register};
use layers::ops::{
    GatedScatter, IndexScores, IndexedAttention, KvWrite, PagedAttention, RopeKvStage, RopeKvWrite,
    StagedAttention,
};

use crate::triton::contiguous_strides;

pub(crate) use kv_write::KV_WRITE_SCALED_CUDA;

/// Fused BF16 attention pre- and post-processing CUDA kernels (`rope_kv_stage`, `rope_kv_write`,
/// `unstage`, and `gated_scatter`), compiled to direct cubins.
pub(super) const FUSED_ATTENTION: Source = Source::Cuda {
    files: &[
        kernel_file!("fused_attention.cu", "attention/fused_attention.cu"),
        kernel_file!(
            "fused_attention_build.py",
            "attention/fused_attention_build.py"
        ),
    ],
    module: "fused_attention_build",
};

/// The compute capability trtllm-gen's FMHA kernels are compiled for: data-center Blackwell,
/// whose tensor memory they compute in.
const TRTLLM_CAPABILITY: u32 = 10;

/// The element types trtllm-gen's library holds dense kernels for, a cache of the queries' own.
const TRTLLM_TYPES: [DType; 2] = [DType::Bf16, DType::F16];

/// The head widths the library's kernels are compiled for.
const TRTLLM_HEADS: [usize; 3] = [64, 128, 256];

/// The pages the library's paged kernels read (`16, 32, 64` use fixed-page cubins; power-of-two
/// pages `>= 128` use the dynamic-page `mNumTokensPerPage = 128` cubins in `fmhaKernels.cuh`).
const TRTLLM_PAGES: [usize; 7] = [16, 32, 64, 128, 256, 512, 1024];

/// The alignment every paged attention program states for its tensor operands, in bytes.
///
/// The tensor-core programs move rows with sixteen-byte vector loads and 128-byte-swizzled TMA
/// boxes and take `i64` strides, so every axis they traverse must step a whole number of
/// sixteen-byte units; a base address on such a unit is the base's to keep (the pool's planes,
/// its tables and every temporary start on one).
const VECTOR_BYTES: usize = 16;

/// The programs paged attention computes with: a deployment's tuning choice, which it states
/// with [`register_paged_attention`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AttentionTactic {
    /// trtllm-gen's FMHA kernels for a cache its library holds kernels for, this package's
    /// Triton programs for every other (the module documentation, **Tactics**).
    #[default]
    Trtllm,
    /// This package's Triton programs (`kernels/attention/paged_attention.py`) for every cache.
    Triton,
}

/// The phase of a trtllm-gen call, as `paged_attention.h` numbers it (`hlse_phase`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Phase {
    /// Packed query rows with their offsets: the context kernels.
    Prefill = 0,
    /// A uniform number of query rows per sequence, aligned to the end of its keys: the
    /// generation kernels.
    Decode = 1,
}

impl Phase {
    /// The phase as the build module's constants name it.
    pub(super) const fn name(self) -> &'static str {
        match self {
            Self::Prefill => "prefill",
            Self::Decode => "decode",
        }
    }
}

/// What every paged call states and every kernel holds it to: its extents, as the tensors give
/// them.
#[derive(Clone, Copy, Debug)]
pub(super) struct Extents {
    pub(super) tokens: usize,
    pub(super) q_heads: usize,
    pub(super) kv_heads: usize,
    pub(super) head_dim: usize,
    pub(super) page: usize,
    pub(super) rows: usize,
    pub(super) max_pages: usize,
    /// The tokens of each row's span in a step of one stride; zero for a packed step.
    pub(super) span: usize,
}

/// Effective per-step attention coordinates, either borrowed from the lent [`Pages`] or
/// overridden per call by [`layers::ops::PagedAttentionArgs`].
#[derive(Clone, Copy)]
pub(super) struct Coords<'a> {
    pub(super) lengths: &'a Tensor,
    pub(super) offsets: &'a Tensor,
    pub(super) queries: &'a Tensor,
    pub(super) slots: &'a Tensor,
    pub(super) span: usize,
    /// The bound of every row's key length in `lengths`, in positions.
    pub(super) max_kv_len: usize,
    /// The keys each query sees, its own included (`[p − window + 1, p]` for a query at `p`);
    /// zero for every key up to its own.
    pub(super) window: usize,
}

/// Whether an FP8 E4M3 cache uses unit scale (1.0) so `kv_write` populates it in a single PDL
/// pass and trtllm-gen's `(BF16 Q, E4M3 KV, BF16 O)` generation kernels can read it directly.
/// `capability` is the device's compute capability major, `None` on a host that serves no GPU
/// ([`crate::triton::capability_major`]), where trtllm-gen's kernels never run.
pub(super) fn trtllm_unit_fp8(
    tactic: AttentionTactic,
    capability: Option<u32>,
    dtype: DType,
    cache: DType,
    head_dim: usize,
    page: usize,
) -> bool {
    tactic == AttentionTactic::Trtllm
        && capability == Some(TRTLLM_CAPABILITY)
        && dtype == DType::Bf16
        && cache == DType::Fp8
        && TRTLLM_HEADS.contains(&head_dim)
        && TRTLLM_PAGES.contains(&page)
}

/// Whether trtllm-gen's library holds a kernel for a cache of `cache` read by `query` queries
/// into an `out` output on a GPU of compute capability major `capability`, at `head_dim`, `page`
/// and `phase`: matching 16-bit types in either phase, a unit-scale E4M3 cache with unit-scale
/// E4M3 queries and BF16 output in either phase (`QkvE4m3OBfloat16`), or a unit-scale E4M3 cache
/// with BF16 queries and output on decode (`SeparateKv` generation kernels). A host that serves no
/// GPU (`capability` is `None`) holds none of them.
pub(super) fn trtllm_matches(
    capability: Option<u32>,
    (query, cache, out): (DType, DType, DType),
    head_dim: usize,
    page: usize,
    phase: Phase,
) -> bool {
    let types_ok = (TRTLLM_TYPES.contains(&query) && cache == query && out == query)
        || (query == DType::Fp8 && cache == DType::Fp8 && out == DType::Bf16)
        || (phase == Phase::Decode
            && query == DType::Bf16
            && cache == DType::Fp8
            && out == DType::Bf16);
    capability == Some(TRTLLM_CAPABILITY)
        && types_ok
        && TRTLLM_HEADS.contains(&head_dim)
        && TRTLLM_PAGES.contains(&page)
}

/// Whether a call under `tactic` runs trtllm-gen's kernels for `extents`: the tactic takes them,
/// and its library holds a kernel for them.
pub(super) fn trtllm_serves(
    tactic: AttentionTactic,
    capability: Option<u32>,
    types: (DType, DType, DType),
    extents: &Extents,
) -> bool {
    let phase = match extents.span {
        0 => Phase::Prefill,
        _ => Phase::Decode,
    };
    tactic == AttentionTactic::Trtllm
        && trtllm_matches(capability, types, extents.head_dim, extents.page, phase)
}

/// Refuses a tensor whose last axis is not contiguous, by name.
pub(super) fn unit_last(operator: &str, name: &str, tensor: &Tensor) -> Result<()> {
    if tensor.strides().last() != Some(&1) {
        return Err(Error::new(format!(
            "{operator}: the {name} has strides {:?}, a unit stride on its last axis expected",
            tensor.strides()
        )));
    }
    Ok(())
}

/// Refuses a tensor an axis of which, other than its unit-stride last, steps no whole number of
/// [`VECTOR_BYTES`]: a view carved at an odd element offset faults inside a program with no
/// word about which operand, so it is refused here, by name.
pub(super) fn vector_strides(operator: &str, name: &str, tensor: &Tensor) -> Result<()> {
    let unit = VECTOR_BYTES / tensor.dtype().size().max(1);
    let strides = tensor.strides();
    let traversed = &strides[..strides.len().saturating_sub(1)];
    if let Some(stride) = traversed.iter().find(|stride| !stride.is_multiple_of(unit)) {
        return Err(Error::new(format!(
            "{operator}: the {name} steps {stride} elements along an axis, not a whole number of \
             {unit}-element ({VECTOR_BYTES}-byte) units"
        )));
    }
    Ok(())
}

/// Refuses a tensor that is not a contiguous `shape` of `dtype`, by name.
pub(super) fn contiguous(operator: &str, name: &str, tensor: &Tensor, dtype: DType) -> Result<()> {
    let shape = tensor.shape();
    if tensor.dtype() != dtype || tensor.strides() != contiguous_strides(&shape) {
        return Err(Error::new(format!(
            "{operator}: the {name} is {:?} {:?} at strides {:?}, contiguous {dtype:?} expected",
            shape,
            tensor.dtype(),
            tensor.strides()
        )));
    }
    Ok(())
}

/// Refuses a column that is not `[length]` U32, by name.
pub(super) fn column(operator: &str, name: &str, tensor: &Tensor, length: usize) -> Result<()> {
    if tensor.shape() != [length] || tensor.dtype() != DType::U32 {
        return Err(Error::new(format!(
            "{operator}: the {name} is {:?} {:?}, [{length}] u32 expected",
            tensor.shape(),
            tensor.dtype()
        )));
    }
    Ok(())
}

/// Refuses a flattened cache-slot column that is not `[length]` I64, by name.
pub(super) fn slot_column(
    operator: &str,
    name: &str,
    tensor: &Tensor,
    length: usize,
) -> Result<()> {
    if tensor.shape() != [length] || tensor.dtype() != DType::I64 {
        return Err(Error::new(format!(
            "{operator}: the {name} is {:?} {:?}, [{length}] i64 expected",
            tensor.shape(),
            tensor.dtype()
        )));
    }
    Ok(())
}

/// The rows of a lent field and the width of their block tables, its columns checked against
/// each other and against the step's `tokens`.
pub(super) fn rows_of(
    operator: &str,
    pages: &Pages,
    coords: Coords<'_>,
    tokens: usize,
) -> Result<(usize, usize)> {
    let [rows, max_pages] = pages.tables.shape()[..] else {
        return Err(Error::new(format!(
            "{operator}: the block tables are {:?}, [rows, width] expected",
            pages.tables.shape()
        )));
    };
    if pages.tables.dtype() != DType::U32 || pages.tables.strides() != [max_pages, 1] {
        return Err(Error::new(format!(
            "{operator}: the block tables are {:?} at strides {:?}, contiguous u32 expected",
            pages.tables.dtype(),
            pages.tables.strides()
        )));
    }
    column(operator, "lengths", coords.lengths, rows)?;
    column(operator, "offsets", coords.offsets, rows + 1)?;
    column(operator, "queries", coords.queries, rows)?;
    slot_column(operator, "slots", coords.slots, tokens)?;
    if rows == 0 || max_pages == 0 || pages.page == 0 {
        return Err(Error::new(format!(
            "{operator}: {rows} rows of {max_pages} blocks of {} positions hold no keys",
            pages.page
        )));
    }
    // A step of one stride lays every row over `span` tokens; a packed step's rows are its
    // offsets'.
    if coords.span > 0 && tokens != rows * coords.span {
        return Err(Error::new(format!(
            "{operator}: {tokens} tokens of {rows} rows do not lay each row over a span of {}",
            coords.span
        )));
    }
    Ok((rows, max_pages))
}

/// Refuses an extent the programs read as an `i32` launch word.
pub(super) fn word(operator: &str, what: &str, value: usize) -> Result<usize> {
    if value > i32::MAX as usize {
        return Err(Error::new(format!(
            "{operator}: {what} of {value} exceeds an i32"
        )));
    }
    Ok(value)
}

/// Precomputed unsigned-division constants `(mul, shift)` such that
/// `((u64::from(n) * u64::from(mul)) >> (32 + shift)) == n / d` for every `0 <= n < 2^31` and
/// every `d >= 2` (returns `(0, 0)` when `d < 2`, where callers skip division).
pub(super) fn fast_div_u31(d: usize) -> (u32, u32) {
    if d < 2 {
        return (0, 0);
    }
    let d64 = d as u64;
    let l = u64::BITS - (d64 - 1).leading_zeros();
    let mul = ((1u128 << (31 + l)) + u128::from(d64) - 1) / u128::from(d64);
    debug_assert!(mul <= u128::from(u32::MAX));
    (mul as u32, l - 1)
}

/// The heads and the head width of `x`, the tensor `name` of `[tokens, heads, head_dim]`, each
/// token's heads contiguous after one another.
pub(super) fn heads_of(operator: &str, name: &str, x: &Tensor) -> Result<(usize, usize, usize)> {
    let [tokens, heads, head_dim] = x.shape()[..] else {
        return Err(Error::new(format!(
            "{operator}: the {name} is {:?}, [tokens, heads, head_dim] expected",
            x.shape()
        )));
    };
    let strides = x.strides();
    if heads == 0 || head_dim == 0 || strides[2] != 1 || (heads > 1 && strides[1] != head_dim) {
        return Err(Error::new(format!(
            "{operator}: the {name} of {:?} has strides {strides:?}: each token's heads of \
             {head_dim} contiguous expected",
            x.shape()
        )));
    }
    Ok((tokens, heads, head_dim))
}

/// The key-value heads, the head width and the page of one plane of a layer's field,
/// `[blocks, page, kv_heads, head_dim]` with a unit last stride.
pub(super) fn plane_of(operator: &str, name: &str, pages: &Pages) -> Result<(usize, usize, usize)> {
    let [_, page, kv_heads, head_dim] = pages.blocks.shape()[..] else {
        return Err(Error::new(format!(
            "{operator}: the {name} are {:?}, [blocks, page, kv_heads, head_dim] expected",
            pages.blocks.shape()
        )));
    };
    unit_last(operator, name, &pages.blocks)?;
    if page != pages.page || kv_heads == 0 || head_dim == 0 {
        return Err(Error::new(format!(
            "{operator}: the {name} are {:?}, blocks of {} positions expected",
            pages.blocks.shape(),
            pages.page
        )));
    }
    Ok((page, kv_heads, head_dim))
}

/// The elements between two blocks of `blocks`, a lent field of an appended context whose
/// entries of a block are contiguous: a view of the device arena, whose blocks lie at the stride
/// of their alignment beside the layer's other fields.
pub(super) fn block_stride(operator: &str, name: &str, blocks: &Tensor) -> Result<usize> {
    let shape = blocks.shape();
    let strides = blocks.strides();
    if shape.is_empty() || strides[1..] != contiguous_strides(&shape[1..])[..] {
        return Err(Error::new(format!(
            "{operator}: the {name} are {shape:?} at strides {strides:?}, each block's entries \
             contiguous expected"
        )));
    }
    Ok(strides[0])
}

/// The per-block scale a plane is read and written through: bound exactly when the plane is
/// E4M3, one F32 entry per block.
///
/// An E4M3 plane without its scale would be read unnormalized, and a scale of another plane
/// would multiply values its write never divided.
pub(super) fn scale_of<'p>(
    operator: &str,
    name: &str,
    pages: &'p Pages,
) -> Result<Option<&'p Tensor>> {
    let blocks = pages.blocks.shape().first().copied().unwrap_or(0);
    let bound = pages.scales.is_bound();
    match (pages.blocks.dtype() == DType::Fp8, bound) {
        (true, true) => {
            let entries: usize = pages.scales.shape().iter().product();
            if pages.scales.dtype() != DType::F32 || entries != blocks {
                return Err(Error::new(format!(
                    "{operator}: the {name}' scales are {:?} {:?}, one f32 per block of {blocks} \
                     expected",
                    pages.scales.shape(),
                    pages.scales.dtype()
                )));
            }
            Ok(Some(&pages.scales))
        }
        (true, false) => Err(Error::new(format!(
            "{operator}: the {name} are E4M3 and lent no block scales"
        ))),
        (false, true) => Err(Error::new(format!(
            "{operator}: the {name} are {:?}, which no block scale belongs to",
            pages.blocks.dtype()
        ))),
        (false, false) => Ok(None),
    }
}

/// Refuses written flags that are not one byte per block of the field: the flag is a byte of
/// the block, and a wider store into it would clobber the blocks that follow.
pub(super) fn flags(operator: &str, name: &str, pages: &Pages) -> Result<()> {
    let blocks = pages.blocks.shape().first().copied().unwrap_or(0);
    let entries: usize = pages.written.shape().iter().product();
    if !pages.written.is_bound() || pages.written.dtype() != DType::U8 || entries != blocks {
        return Err(Error::new(format!(
            "{operator}: the {name}' written flags are {:?} {:?}, one u8 per block of {blocks} \
             expected",
            pages.written.shape(),
            pages.written.dtype()
        )));
    }
    Ok(())
}

/// The column a caller states, `given`, where it is bound, else the lent one.
pub(super) fn stated<'t>(given: &'t Tensor, lent: &'t Tensor) -> &'t Tensor {
    match given.is_bound() {
        true => given,
        false => lent,
    }
}

pub(crate) fn register() {
    register_paged_attention(AttentionTactic::default());
    register::kernel::<IndexScores>("", indexed::BuiltinIndexScores);
    register::kernel::<IndexedAttention>("", indexed::BuiltinIndexedAttention);
}

/// Registers the built-in `kv_write`, `paged_attention`, `staged_attention`, `rope_kv_stage`,
/// `rope_kv_write` and `gated_scatter` computing with the programs `tactic` selects, for every
/// call of the operators. A deployment's `main` calls it to choose the tactic: its module's
/// registration covers the built-in one.
pub fn register_paged_attention(tactic: AttentionTactic) {
    register::kernel::<KvWrite>("", kv_write::BuiltinKvWrite { tactic });
    register::kernel::<PagedAttention>("", paged::BuiltinPagedAttention { tactic });
    register::kernel::<StagedAttention>("", paged::BuiltinStagedAttention { tactic });
    register::kernel::<RopeKvStage>("", rope_kv::BuiltinRopeKvStage { tactic });
    register::kernel::<RopeKvWrite>("", rope_kv::BuiltinRopeKvWrite { tactic });
    register::kernel::<GatedScatter>("", scatter::BuiltinGatedScatter { tactic });
}

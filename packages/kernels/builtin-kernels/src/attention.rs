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
//! stride. Every other cache (an E4M3
//! page with one scale per block, a dense page of another type than the queries) runs this
//! package's Triton programs, which widen each element to FP32 as they read it.
//!
//! A deployment chooses the tactic of `paged_attention` ([`AttentionTactic`]): the default
//! selects as above, and [`register_paged_attention`] with [`AttentionTactic::Triton`] runs the
//! Triton programs for every cache, one program family on every GPU and cache type.
//! `staged_attention` keeps the selection above: its caller stages a verification's queries for
//! the trtllm-gen kernels (`rope_kv_stage`).

use hlse::compute::{self, Arg, Constant, File, Grid, Source, Value};
use hlse::context::{self, Pages};
use hlse::kernel::{Kernel, answer_query};
use hlse::progress::{KeptEntries, KeptEntriesArgs};
use hlse::tensor::{DType, Tensor};
use hlse::{Error, Result, kernel_file, register};
use layers::ops::{
    ActAndMulArgs, DEFAULT_SPAN, GatedScatter, GatedScatterArgs, INDEX_KEYS, IndexScores,
    IndexScoresArgs, IndexedAttention, IndexedAttentionArgs, KEYS, KvWrite, KvWriteArgs,
    PagedAttention, PagedAttentionArgs, RopeKvStage, RopeKvStageArgs, RopeKvWrite, RopeKvWriteArgs,
    StagedAttention, StagedAttentionArgs, VALUES, activation,
};

use crate::triton::{
    F32_ARG, F32_PTR_UNALIGNED, I32_ARG, I32_PTR, I32_PTR_UNALIGNED, I64_ARG, I64_PTR_UNALIGNED,
    abi_dtype_name, contiguous_strides, copy, native_dtype_code, ptr, ptr_unaligned,
};

/// The paged programs' source: a decode program and a prefill program of one module.
const PAGED_FILES: &[File] = &[kernel_file!(
    "paged_attention.py",
    "attention/paged_attention.py"
)];

/// The decode program: one program per (query row, query head) traverses the row's pages with
/// a running maximum, normaliser and accumulator.
const DECODE: Source = Source::Triton {
    files: PAGED_FILES,
    module: "paged_attention",
    kernel: "_paged_attention_decode_kernel",
};

/// The prefill program: one program per tile of a row's query tokens and one key-value head,
/// causally masked.
const PREFILL: Source = Source::Triton {
    files: PAGED_FILES,
    module: "paged_attention",
    kernel: "_paged_attention_prefill_kernel",
};

/// trtllm-gen's FMHA launch code with this package's entry, compiled against the pinned
/// library's generated kernel table, with the cubins a compilation can select published beside
/// the module (`kernels/attention/trtllm/build.py`).
const TRTLLM: Source = Source::Cuda {
    files: &[
        kernel_file!("build.py", "attention/trtllm/build.py"),
        kernel_file!("entry.cu", "attention/trtllm/entry.cu"),
        kernel_file!("paged_attention.h", "attention/trtllm/paged_attention.h"),
    ],
    module: "build",
};

/// The staging of a verification's queries at the end of each row's span, and of the outputs
/// back (`kernels/attention/stage.py`).
const STAGE: Source = Source::Triton {
    files: &[kernel_file!("stage.py", "attention/stage.py")],
    module: "stage",
    kernel: "_stage_kernel",
};

/// Fused BF16 attention pre- and post-processing CUDA kernels (`rope_kv_stage` and
/// `gated_scatter`), compiled to direct cubins.
const FUSED_ATTENTION: Source = Source::Cuda {
    files: &[
        kernel_file!("fused_attention.cu", "attention/fused_attention.cu"),
        kernel_file!(
            "fused_attention_build.py",
            "attention/fused_attention_build.py"
        ),
    ],
    module: "fused_attention_build",
};

/// The scatter of a step's keys and values into dense pages of one type.
const KV_WRITE: Source = Source::Triton {
    files: &[kernel_file!("kv_write.py", "attention/kv_write.py")],
    module: "kv_write",
    kernel: "_kv_write_kernel",
};

/// The base's check of the slots a caller states itself ([`owned`]), a program of the write's
/// source.
const OWN_SLOTS: Source = Source::Triton {
    files: &[kernel_file!("kv_write.py", "attention/kv_write.py")],
    module: "kv_write",
    kernel: "_own_slots_kernel",
};

/// The tokens one program of [`OWN_SLOTS`] checks.
const OWN_SLOTS_BLOCK: usize = 256;

/// Fused Blackwell PDL CUDA quantizing write of both key and value E4M3 planes in one launch
/// (`kernels/attention/kv_write_scaled_cuda.cu`).
pub(crate) const KV_WRITE_SCALED_CUDA: Source = Source::Cuda {
    files: &[
        kernel_file!(
            "kv_write_scaled_build.py",
            "attention/kv_write_scaled_build.py"
        ),
        kernel_file!(
            "kv_write_scaled_cuda.cu",
            "attention/kv_write_scaled_cuda.cu"
        ),
    ],
    module: "kv_write_scaled_build",
};

/// `index_scores`'s program: one program per block of columns of a tile of tokens.
const INDEX_SCORES: Source = Source::Triton {
    files: &[kernel_file!("index_scores.py", "attention/index_scores.py")],
    module: "index_scores",
    kernel: "_index_scores_kernel",
};

/// `indexed_attention`'s program over a BF16, FP16 or FP32 cache: one program per (query head,
/// token).
const INDEXED_ATTENTION: Source = Source::Triton {
    files: &[kernel_file!(
        "indexed_attention.py",
        "attention/indexed_attention.py"
    )],
    module: "indexed_attention",
    kernel: "_indexed_attention_kernel",
};

/// `indexed_attention`'s program over an E4M3 cache: one program per (key/value head, token).
const INDEXED_ATTENTION_SCALED: Source = Source::Triton {
    files: &[kernel_file!(
        "indexed_attention_scaled.py",
        "attention/indexed_attention_scaled.py"
    )],
    module: "indexed_attention_scaled",
    kernel: "_indexed_attention_scaled_kernel",
};

/// The element types trtllm-gen's library holds dense kernels for, a cache of the queries' own.
const TRTLLM_TYPES: [DType; 2] = [DType::Bf16, DType::F16];

/// The head widths the library's kernels are compiled for.
const TRTLLM_HEADS: [usize; 3] = [64, 128, 256];

/// The pages the library's paged kernels read (`16, 32, 64` use fixed-page cubins; power-of-two
/// pages `>= 128` use the dynamic-page `mNumTokensPerPage = 128` cubins in `fmhaKernels.cuh`).
const TRTLLM_PAGES: [usize; 7] = [16, 32, 64, 128, 256, 512, 1024];

/// The elements of one cache row a cache-write program covers: the head width rounded up to a
/// power of two, at most this many.
const WRITE_TILE: usize = 128;

/// The most (query token, query head) pairs one prefill program holds, its `BLOCK_Q ·
/// GROUP_PAD`, and the most elements its query tile holds, which lowers the pairs for a wide
/// head so that the tile, its accumulator and the key tile fit one multiprocessor without
/// spilling (`TILE_ROWS`, `TILE_ELEMENTS` of `paged_attention.py`).
const TILE_ROWS: usize = 128;
const TILE_ELEMENTS: usize = 16384;

/// The key tile's elements, `TILE · HEAD_DIM` (`KEY_TILE_ELEMENTS` of `paged_attention.py`).
const KEY_TILE_ELEMENTS: usize = 8192;

/// The prefill program's warps and software-pipelining stages: eight warps over its query tile,
/// and the next key tile's loads in flight during this one's products (`PREFILL_OPTIONS`).
const PREFILL_WARPS: i64 = 8;
const PREFILL_STAGES: i64 = 2;

/// The decode program's stages: Triton's default on an NVIDIA target, the decode program
/// stating none of its own.
const DECODE_STAGES: i64 = 3;

/// The most elements one staging program moves of a row.
const STAGE_BLOCK: usize = 1024;

/// The warps of the indexer's programs.
const INDEXED_WARPS: i64 = 4;

/// The product rows of one `index_scores` program: its tile's tokens times their padded heads.
const INDEX_SCORE_ROWS: usize = 128;

/// The index-key groups one `index_scores` program scores.
const INDEX_SCORE_COLUMNS: usize = 64;

/// The elements of the widest FP32 tile of `indexed_attention`'s program over a BF16, FP16 or
/// FP32 cache (a block of cached rows), which bounds its rows for a wide head so that the tile
/// stays in registers.
const INDEXED_TILE_ELEMENTS: usize = 8192;

/// The selection entries one tile of `indexed_attention`'s online softmax over an E4M3 cache
/// takes, its warps and the tiles its loads run ahead: vLLM's sparse GQA kernel's configuration
/// for prompt batches (`_select_config` with `use_prefill_config`, `num_stages = 2`).
const INDEXED_TILE: usize = 32;
const INDEXED_ATTENTION_WARPS: i64 = 1;
const INDEXED_STAGES: i64 = 2;

/// The phase of a trtllm-gen call, as `paged_attention.h` numbers it (`hlse_phase`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Phase {
    /// Packed query rows with their offsets: the context kernels.
    Prefill = 0,
    /// A uniform number of query rows per sequence, aligned to the end of its keys: the
    /// generation kernels.
    Decode = 1,
}

impl Phase {
    /// The phase as the build module's constants name it.
    const fn name(self) -> &'static str {
        match self {
            Self::Prefill => "prefill",
            Self::Decode => "decode",
        }
    }
}

/// What every paged call states and every kernel holds it to: its extents, as the tensors give
/// them.
#[derive(Clone, Copy, Debug)]
struct Extents {
    tokens: usize,
    q_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    page: usize,
    rows: usize,
    max_pages: usize,
    /// The tokens of each row's span in a step of one stride; zero for a packed step.
    span: usize,
}

/// Refuses a tensor whose last axis is not contiguous, by name.
fn unit_last(operator: &str, name: &str, tensor: &Tensor) -> Result<()> {
    if tensor.strides().last() != Some(&1) {
        return Err(Error::new(format!(
            "{operator}: the {name} has strides {:?}, a unit stride on its last axis expected",
            tensor.strides()
        )));
    }
    Ok(())
}

/// The alignment every paged attention program states for its tensor operands, in bytes.
///
/// The tensor-core programs move rows with sixteen-byte vector loads and 128-byte-swizzled TMA
/// boxes and take `i64` strides, so every axis they traverse must step a whole number of
/// sixteen-byte units; a base address on such a unit is the base's to keep (the pool's planes,
/// its tables and every temporary start on one).
const VECTOR_BYTES: usize = 16;

/// Refuses a tensor an axis of which, other than its unit-stride last, steps no whole number of
/// [`VECTOR_BYTES`]: a view carved at an odd element offset faults inside a program with no
/// word about which operand, so it is refused here, by name.
fn vector_strides(operator: &str, name: &str, tensor: &Tensor) -> Result<()> {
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
fn contiguous(operator: &str, name: &str, tensor: &Tensor, dtype: DType) -> Result<()> {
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
fn column(operator: &str, name: &str, tensor: &Tensor, length: usize) -> Result<()> {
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
fn slot_column(operator: &str, name: &str, tensor: &Tensor, length: usize) -> Result<()> {
    if tensor.shape() != [length] || tensor.dtype() != DType::I64 {
        return Err(Error::new(format!(
            "{operator}: the {name} is {:?} {:?}, [{length}] i64 expected",
            tensor.shape(),
            tensor.dtype()
        )));
    }
    Ok(())
}

/// Effective per-step attention coordinates, either borrowed from the lent [`Pages`] or
/// overridden per call by [`PagedAttentionArgs`].
#[derive(Clone, Copy)]
struct Coords<'a> {
    lengths: &'a Tensor,
    offsets: &'a Tensor,
    queries: &'a Tensor,
    slots: &'a Tensor,
    span: usize,
    /// The bound of every row's key length in `lengths`, in positions.
    max_kv_len: usize,
    /// The keys each query sees, its own included (`[p − window + 1, p]` for a query at `p`);
    /// zero for every key up to its own.
    window: usize,
}

/// The rows of a lent field and the width of their block tables, its columns checked against
/// each other and against the step's `tokens`.
fn rows_of(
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

/// The cache-write tile of heads `head_dim` elements wide.
fn write_tile(head_dim: usize) -> usize {
    head_dim
        .clamp(1, WRITE_TILE)
        .next_power_of_two()
        .min(WRITE_TILE)
}

/// Refuses an extent the programs read as an `i32` launch word.
fn word(operator: &str, what: &str, value: usize) -> Result<usize> {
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
fn fast_div_u31(d: usize) -> (u32, u32) {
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
fn heads_of(operator: &str, name: &str, x: &Tensor) -> Result<(usize, usize, usize)> {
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
fn plane_of(operator: &str, name: &str, pages: &Pages) -> Result<(usize, usize, usize)> {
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
fn block_stride(operator: &str, name: &str, blocks: &Tensor) -> Result<usize> {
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
fn scale_of<'p>(operator: &str, name: &str, pages: &'p Pages) -> Result<Option<&'p Tensor>> {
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
fn flags(operator: &str, name: &str, pages: &Pages) -> Result<()> {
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

/// Writes the step's `key` and `value`, `[tokens, kv_heads, head_dim]` each, into the layer's
/// `keys` and `values`, in place: token `t` into slot `slots[t]` of both planes, raising the
/// written flag of every block that receives a row. A negative slot writes nothing, and
/// neither does a slot past the planes' blocks: the programs bound every slot by the plane's
/// `blocks · block_size`, the pages of the device arena the plane is a view of. Both planes are
/// views of the arena at one page stride, a page holding the layer's keys and then its values.
///
/// The planes' element type decides the write. Dense planes, BF16, F16 or F32 in both, receive
/// the rows rounded once into their type, to nearest even, both planes in one launch. E4M3
/// planes receive the rows quantized, both planes in one launch, each page by its own scale:
///
/// ```text
/// proposed = max(|certain rows written to the page|) / 448
/// scale    = max(scale, proposed) for a page that holds entries, and proposed otherwise
/// page     = e4m3(page · old scale / scale)             when the page's scale grew
/// row      = e4m3(clamp(row / scale, ±448))             for every row, a draft's included
/// ```
///
/// so the rows a page already holds keep their decoded values. A page holds entries when the
/// first row written into it is past its first position. A draft neither grows the scale nor
/// re-encodes the page, so what a page commits depends on no draft a verification rejects; a page
/// that receives only drafts and holds nothing takes its scale from its first draft. The drafts
/// are the tokens past the first of each row's span in a step of a stride above one
/// ([`Pages::span`]), whose unquantized rows the write keeps in [`Pages::entries`] for the commit
/// to write the standing ones from (`hlse::progress::CommitEntries`), and every token of a
/// write `ahead` of the step's own: the tokens a caller places by coordinates it states itself,
/// a drafter's chained pass past the step's tokens ([`owned`]), which the next step writes again.
fn write(
    operator: &str,
    tactic: AttentionTactic,
    (key, value): (&Tensor, &Tensor),
    keys: &mut Pages,
    values: &mut Pages,
    slots: &Tensor,
    ahead: bool,
) -> Result<()> {
    let (tokens, heads, head_dim) = heads_of(operator, "keys", key)?;
    if value.shape() != key.shape() || value.dtype() != key.dtype() {
        return Err(Error::new(format!(
            "{operator}: keys {:?} {:?} and values {:?} {:?}: one shape and element type \
             expected",
            key.shape(),
            key.dtype(),
            value.shape(),
            value.dtype()
        )));
    }
    heads_of(operator, "values", value)?;
    slot_column(operator, "slots", slots, tokens)?;
    let (page, kv_heads, kv_dim) = plane_of(operator, "keys", keys)?;
    if plane_of(operator, "values", values)? != (page, kv_heads, kv_dim)
        || (kv_heads, kv_dim) != (heads, head_dim)
    {
        return Err(Error::new(format!(
            "{operator}: a step's {heads} heads of {head_dim} into key planes {:?} and value \
             planes {:?}",
            keys.blocks.shape(),
            values.blocks.shape()
        )));
    }
    flags(operator, "keys", keys)?;
    flags(operator, "values", values)?;
    scale_of(operator, "keys", keys)?;
    scale_of(operator, "values", values)?;

    let dense = |dtype| matches!(dtype, DType::Bf16 | DType::F16 | DType::F32);
    let dtype = key.dtype();
    match (keys.blocks.dtype(), values.blocks.dtype()) {
        (DType::Fp8, DType::Fp8) => {
            let (capability, _) = compute::properties()?.capability;
            if trtllm_unit_fp8(tactic, capability, dtype, DType::Fp8, head_dim, page) {
                return write_direct(
                    operator,
                    (key, value),
                    keys,
                    values,
                    slots,
                    (tokens, heads, head_dim, page),
                    true,
                );
            }
            write_scaled_pair(operator, (key, value), keys, values, slots, ahead)
        }
        (cache, other) if cache == other && dense(cache) && dense(dtype) => write_direct(
            operator,
            (key, value),
            keys,
            values,
            slots,
            (tokens, heads, head_dim, page),
            false,
        ),
        (cache, other) => Err(Error::new(format!(
            "{operator}: {cache:?} keys and {other:?} values over {dtype:?} projections: a cache \
             is bf16, f16 or f32 in both planes, or E4M3 in both"
        ))),
    }
}

/// Scatters `key` and `value` into dense or unit-scale FP8 cache pages in a single PDL launch
/// (`kernels/attention/kv_write.py`). When `unit_fp8` is true, values are clamped to `[-448, 448]`
/// before E4M3 rounding and per-page scales are recorded as `1.0` so both trtllm-gen decode and
/// Triton prefill read identical unit-scale values.
fn write_direct(
    operator: &str,
    (key, value): (&Tensor, &Tensor),
    keys: &mut Pages,
    values: &mut Pages,
    slots: &Tensor,
    (tokens, heads, head_dim, page): (usize, usize, usize, usize),
    unit_fp8: bool,
) -> Result<()> {
    let dtype = key.dtype();
    let cache = keys.blocks.dtype();
    let tile = write_tile(head_dim);
    // The blocks both planes hold, which bound every slot the program writes.
    let pages = keys.blocks.shape()[0].min(values.blocks.shape()[0]);
    let stride = block_stride(operator, "keys", &keys.blocks)?;
    if block_stride(operator, "values", &values.blocks)? != stride {
        return Err(Error::new(format!(
            "{operator}: key planes at strides {:?} and value planes at {:?}: one page stride \
             expected",
            keys.blocks.strides(),
            values.blocks.strides()
        )));
    }
    let module = compute::module(
        KV_WRITE,
        &[
            ("key_ptr", ptr_unaligned(dtype)),
            ("value_ptr", ptr_unaligned(dtype)),
            ("key_cache_ptr", ptr_unaligned(cache)),
            ("value_cache_ptr", ptr_unaligned(cache)),
            ("slots_ptr", I64_PTR_UNALIGNED),
            ("key_initialized_ptr", ptr_unaligned(DType::U8)),
            ("value_initialized_ptr", ptr_unaligned(DType::U8)),
            ("key_scale_ptr", F32_PTR_UNALIGNED),
            ("value_scale_ptr", F32_PTR_UNALIGNED),
            ("tokens", I64_ARG),
            ("key_row_stride", I64_ARG),
            ("value_row_stride", I64_ARG),
            ("page", I32_ARG),
            ("pages", I64_ARG),
            ("page_stride", I64_ARG),
            ("heads", I32_ARG),
            ("head_dim", I32_ARG),
            ("TILE", Value::from(tile)),
            ("PDL", Value::Bool(true)),
            ("UNIT_FP8", Value::Bool(unit_fp8)),
            ("num_warps", Value::Integer(4)),
        ],
    )?;
    let (key_scale_arg, value_scale_arg) = if unit_fp8 {
        (Arg::Write(&mut keys.scales), Arg::Write(&mut values.scales))
    } else {
        (Arg::from(0), Arg::from(0))
    };
    compute::launch(
        &module,
        Grid::new([tokens, (heads * head_dim).div_ceil(tile), 1]),
        &mut [
            Arg::Read(key),
            Arg::Read(value),
            Arg::Write(&mut keys.blocks),
            Arg::Write(&mut values.blocks),
            Arg::Read(slots),
            Arg::Write(&mut keys.written),
            Arg::Write(&mut values.written),
            key_scale_arg,
            value_scale_arg,
            Arg::from(tokens),
            Arg::from(key.strides()[0]),
            Arg::from(value.strides()[0]),
            Arg::from(word(operator, "a page", page)?),
            Arg::from(pages),
            Arg::from(stride),
            Arg::from(word(operator, "a head count", heads)?),
            Arg::from(word(operator, "a head", head_dim)?),
        ],
    )
}

/// The slots a write of the step's tokens takes: the lent ones, `keys.slots`, which the base
/// computed from the rows' tables and writable bits, when the caller states none; otherwise the
/// caller's `given` slots as the base checks them on the device ([`OWN_SLOTS`]), each token's
/// kept only where it is the slot the token's row's table gives its position, in a block the
/// step may write, and `u32::MAX` (no write) elsewhere.
///
/// A token's row and position are those its coordinates state: `lengths`, `offsets` and
/// `queries`, each the caller's where it states them (a drafter's chain step places one token a
/// row past the step's own) and the lent ones otherwise. Whatever slots and coordinates a model
/// computes, its tokens thus write only blocks the rows' tables lend the step writable: no block
/// of a request outside the step, no shared block, nothing past the arena.
/// Validates the caller-supplied `given` slots and the layer's page tables / coordinates required
/// to verify slot ownership, returning `(rows, table_width)`.
fn validate_owned_tables(
    operator: &str,
    given: &Tensor,
    keys: &Pages,
    (lengths, offsets, queries): (&Tensor, &Tensor, &Tensor),
    tokens: usize,
) -> Result<(usize, usize)> {
    slot_column(operator, "slots", given, tokens)?;
    let [rows, width] = keys.tables.shape()[..] else {
        return Err(Error::new(format!(
            "{operator}: the block tables are {:?}, [rows, width] expected",
            keys.tables.shape()
        )));
    };
    contiguous(operator, "block tables", &keys.tables, DType::U32)?;
    contiguous(operator, "writable bits", &keys.writable, DType::U32)?;
    if keys.writable.shape() != keys.tables.shape() {
        return Err(Error::new(format!(
            "{operator}: writable bits {:?} for block tables {:?}: one bit an entry expected",
            keys.writable.shape(),
            keys.tables.shape()
        )));
    }
    column(operator, "lengths", lengths, rows)?;
    column(operator, "offsets", offsets, rows + 1)?;
    column(operator, "queries", queries, rows)?;
    Ok((rows, width))
}

fn owned(
    operator: &str,
    given: &Tensor,
    keys: &Pages,
    (lengths, offsets, queries): (&Tensor, &Tensor, &Tensor),
    tokens: usize,
) -> Result<Tensor> {
    if !given.is_bound() {
        return keys.slots.narrow(0, 0, keys.slots.len());
    }
    let (rows, width) =
        validate_owned_tables(operator, given, keys, (lengths, offsets, queries), tokens)?;

    let mut slots = Tensor::temporary(&[tokens], DType::I64);
    if tokens == 0 || rows == 0 {
        return Ok(slots);
    }
    let module = compute::module(
        OWN_SLOTS,
        &[
            ("slots_ptr", ptr(DType::I64)),
            ("tables_ptr", ptr(DType::U32)),
            ("writable_ptr", ptr(DType::U32)),
            ("offsets_ptr", ptr(DType::U32)),
            ("lengths_ptr", ptr(DType::U32)),
            ("queries_ptr", ptr(DType::U32)),
            ("owned_ptr", ptr(DType::I64)),
            ("tokens", I64_ARG),
            ("rows", I64_ARG),
            ("width", I64_ARG),
            ("page", I64_ARG),
            ("steps", I32_ARG),
            ("BLOCK", Value::from(OWN_SLOTS_BLOCK)),
            ("PDL", Value::Bool(true)),
            ("num_warps", Value::Integer(4)),
        ],
    )?;
    // The halvings that bisect `rows` spans down to one: its bit length.
    let steps = usize::BITS - rows.leading_zeros();
    compute::launch(
        &module,
        Grid::linear(tokens.div_ceil(OWN_SLOTS_BLOCK)),
        &mut [
            Arg::Read(given),
            Arg::Read(&keys.tables),
            Arg::Read(&keys.writable),
            Arg::Read(offsets),
            Arg::Read(lengths),
            Arg::Read(queries),
            Arg::Write(&mut slots),
            Arg::from(tokens),
            Arg::from(rows),
            Arg::from(width),
            Arg::from(keys.page),
            Arg::from(steps as usize),
        ],
    )?;
    Ok(slots)
}

/// The column a caller states, `given`, where it is bound, else the lent one.
fn stated<'t>(given: &'t Tensor, lent: &'t Tensor) -> &'t Tensor {
    match given.is_bound() {
        true => given,
        false => lent,
    }
}

/// Fused quantizing write of `(key, value)`, `[tokens, heads, head_dim]` of BF16 or F32, into
/// both E4M3 planes and their page scales in one Blackwell PDL CUDA launch ([`write`]), a
/// verification's drafts kept in the planes' step entries.
fn write_scaled_pair(
    operator: &str,
    (key, value): (&Tensor, &Tensor),
    keys: &mut Pages,
    values: &mut Pages,
    slots: &Tensor,
    ahead: bool,
) -> Result<()> {
    let dtype = key.dtype();
    let kernel = match dtype {
        DType::Bf16 => "hlse_kv_write_scaled_bf16",
        DType::F32 => "hlse_kv_write_scaled_f32",
        _ => {
            return Err(Error::new(format!(
                "{operator}: an E4M3 cache is written from bf16 or f32 rows, not {dtype:?}"
            )));
        }
    };
    let [tokens, heads, head_dim] = key.shape()[..] else {
        return Err(Error::new(format!(
            "{operator}: the rows are {:?}, [tokens, heads, head_dim] expected",
            key.shape()
        )));
    };
    if tokens == 0 {
        return Ok(());
    }
    if !crate::triton::capability_at_least(9, 0)? {
        return Err(Error::new(format!(
            "{operator}: scaled E4M3 KV cache writes require compute capability >= 9.0"
        )));
    }
    let page = keys.page;
    let key_stride = block_stride(operator, "keys", &keys.blocks)?;
    let value_stride = block_stride(operator, "values", &values.blocks)?;
    let key_pages = keys.blocks.shape()[0];
    let value_pages = values.blocks.shape()[0];
    let row_width = heads * head_dim;

    // A verification keeps its drafts' rows for the commit, `row_width` F32 a token of each
    // plane's step entries, which the base lends for a step of a stride above one.
    let span = keys.span;
    let kept = span > 1 && !ahead;
    if kept {
        for (name, entries) in [("keys", &keys.entries), ("values", &values.entries)] {
            let held = entries.shape().first().copied().unwrap_or(0);
            let width: usize = entries.shape().iter().skip(1).product();
            if !entries.is_bound() || held < tokens || width != row_width {
                return Err(Error::new(format!(
                    "{operator}: a verification of {tokens} tokens of {row_width} keeps its \
                     drafts' {name} in step entries {:?}",
                    entries.shape()
                )));
            }
            contiguous(operator, "step entries", entries, DType::F32)?;
        }
    }

    let module = compute::module(KV_WRITE_SCALED_CUDA, &[("KERNEL", Value::Text(kernel))])?;
    let mut arguments = vec![Arg::Read(key), Arg::Read(value)];
    match kept {
        true => {
            arguments.push(Arg::Write(&mut keys.entries));
            arguments.push(Arg::Write(&mut values.entries));
        }
        // A null pointer: the kernel keeps no draft.
        false => arguments.extend([Arg::from(0_u64), Arg::from(0_u64)]),
    }
    arguments.extend([
        Arg::Read(slots),
        Arg::Write(&mut keys.scales),
        Arg::Write(&mut values.scales),
        Arg::Write(&mut keys.blocks),
        Arg::Write(&mut values.blocks),
        Arg::Write(&mut keys.written),
        Arg::Write(&mut values.written),
        Arg::from(tokens),
        Arg::from(key.strides()[0]),
        Arg::from(value.strides()[0]),
        Arg::from(word(operator, "a page", page)?),
        Arg::from(key_pages),
        Arg::from(value_pages),
        Arg::from(key_stride),
        Arg::from(value_stride),
        Arg::from(word(operator, "a row width", row_width)?),
        Arg::from(word(operator, "a span", span)?),
        Arg::from(usize::from(ahead)),
    ]);
    compute::launch(&module, Grid::new([tokens, 2, 1]), &mut arguments)
}

/// Checks a paged attention's queries, output and planes against each other and against the
/// lent rows, and returns its extents.
///
/// A table's entries are blocks below the pool's, and nothing here checks that: a program
/// dereferences every entry it reads with no bound, so the invariant belongs to the table's
/// producer, the base, and a check here would have to read device memory.
fn extents(
    operator: &str,
    query: &Tensor,
    out: &Tensor,
    (keys, values): (&Pages, &Pages),
    coords: Coords<'_>,
) -> Result<Extents> {
    let max_kv_len = coords.max_kv_len;
    let (tokens, q_heads, head_dim) = heads_of(operator, "queries", query)?;
    if out.shape() != query.shape() {
        return Err(Error::new(format!(
            "{operator}: the output is {:?}, the queries' {:?} expected",
            out.shape(),
            query.shape()
        )));
    }
    heads_of(operator, "output", out)?;

    let (page, kv_heads, kv_dim) = plane_of(operator, "keys", keys)?;
    if plane_of(operator, "values", values)? != (page, kv_heads, kv_dim)
        || values.blocks.dtype() != keys.blocks.dtype()
        || values.blocks.strides() != keys.blocks.strides()
    {
        return Err(Error::new(format!(
            "{operator}: key planes {:?} {:?} and value planes {:?} {:?}: one layout expected",
            keys.blocks.shape(),
            keys.blocks.dtype(),
            values.blocks.shape(),
            values.blocks.dtype()
        )));
    }
    if kv_dim != head_dim || !q_heads.is_multiple_of(kv_heads) {
        return Err(Error::new(format!(
            "{operator}: {q_heads} query heads of {head_dim} do not group {kv_heads} key heads \
             of {kv_dim}"
        )));
    }
    if max_kv_len < page {
        return Err(Error::new(format!(
            "{operator}: a {max_kv_len}-key bound is shorter than a {page}-position block"
        )));
    }
    // The programs read the window as an `i32` word, and trtllm-gen as its `int` reach.
    word(operator, "a window", coords.window)?;
    for (name, tensor) in [
        ("queries", query),
        ("output", out),
        ("keys", &keys.blocks),
        ("values", &values.blocks),
    ] {
        vector_strides(operator, name, tensor)?;
    }
    let (rows, max_pages) = rows_of(operator, keys, coords, tokens)?;
    if keys.workspace.dtype() != DType::U8 || keys.workspace.shape().iter().product::<usize>() == 0
    {
        return Err(Error::new(format!(
            "{operator}: the workspace is {:?} {:?}, a non-empty u8 region expected",
            keys.workspace.shape(),
            keys.workspace.dtype()
        )));
    }

    Ok(Extents {
        tokens,
        q_heads,
        kv_heads,
        head_dim,
        page,
        rows,
        max_pages,
        span: coords.span,
    })
}

/// The compute capability trtllm-gen's FMHA kernels are compiled for: data-center Blackwell,
/// whose tensor memory they compute in.
const TRTLLM_CAPABILITY: u32 = 10;

/// Whether an FP8 E4M3 cache uses unit scale (1.0) so `kv_write` populates it in a single PDL
/// pass and trtllm-gen's `(BF16 Q, E4M3 KV, BF16 O)` generation kernels can read it directly.
fn trtllm_unit_fp8(
    tactic: AttentionTactic,
    capability: u32,
    dtype: DType,
    cache: DType,
    head_dim: usize,
    page: usize,
) -> bool {
    tactic == AttentionTactic::Trtllm
        && capability == TRTLLM_CAPABILITY
        && dtype == DType::Bf16
        && cache == DType::Fp8
        && TRTLLM_HEADS.contains(&head_dim)
        && TRTLLM_PAGES.contains(&page)
}

/// Whether trtllm-gen's library holds a kernel for a cache of `cache` read by `query` queries
/// into an `out` output on a GPU of compute capability major `capability`, at `head_dim`, `page`
/// and `phase`: matching 16-bit types in either phase, a unit-scale E4M3 cache with unit-scale
/// E4M3 queries and BF16 output in either phase (`QkvE4m3OBfloat16`), or a unit-scale E4M3 cache
/// with BF16 queries and output on decode (`SeparateKv` generation kernels).
fn trtllm_matches(
    capability: u32,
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
    capability == TRTLLM_CAPABILITY
        && types_ok
        && TRTLLM_HEADS.contains(&head_dim)
        && TRTLLM_PAGES.contains(&page)
}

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

/// Whether a call under `tactic` runs trtllm-gen's kernels for `extents`: the tactic takes them,
/// and its library holds a kernel for them.
fn trtllm_serves(
    tactic: AttentionTactic,
    capability: u32,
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

/// The paged attention of `query` over the layer's `keys` and `values` into `out`, with the
/// programs `tactic`, the cache and the extents select (the module documentation); `pre_staged`
/// when the caller staged a verification's queries for trtllm-gen's kernels.
fn attend(
    operator: &str,
    (tactic, pre_staged): (AttentionTactic, bool),
    (query, out): (&Tensor, &mut Tensor),
    (keys, values): (&mut Pages, &Pages),
    coords: Coords<'_>,
    scale: f32,
) -> Result<()> {
    let extents = extents(operator, query, out, (keys, values), coords)?;
    // The planes' element type decides whether they are read through scales, so a mismatch in
    // either direction is refused before any tactic reads them.
    let key_scaled = scale_of(operator, "keys", keys)?.is_some();
    let value_scale = scale_of(operator, "values", values)?;

    let (capability, _) = compute::properties()?.capability;
    let types = (query.dtype(), keys.blocks.dtype(), out.dtype());
    if trtllm_serves(tactic, capability, types, &extents) {
        return match extents.span {
            // A verification's rows hold up to `span` queries each: the generation kernels
            // read them from the end of each row's span, where staging places them. When the
            // caller already staged `query` (e.g. via `rope_kv_stage`) and will un-stage `out`
            // (e.g. via `gated_scatter`), skip both staging copies.
            span if span > 1 && !pre_staged => {
                let width = extents.q_heads * extents.head_dim;
                let shape = [extents.tokens, extents.q_heads, extents.head_dim];
                let mut staged = Tensor::temporary(&shape, query.dtype());
                stage(query, &mut staged, coords.queries, (span, width), true)?;
                let mut attended = Tensor::temporary(&shape, out.dtype());
                launch_trtllm(
                    &staged,
                    (keys, values),
                    coords,
                    extents,
                    scale,
                    &mut attended,
                )?;
                stage(&attended, out, coords.queries, (span, width), false)
            }
            _ => launch_trtllm(query, (keys, values), coords, extents, scale, out),
        };
    }
    let scales = (key_scaled.then_some(&keys.scales), value_scale);
    launch_triton(query, (keys, values), coords, scales, extents, scale, out)
}

/// Moves the rows of `source` into `target`, both `[rows · span, heads, head_dim]` with each
/// token's `width = heads · head_dim` elements contiguous: into the staged layout, each row's
/// `queries[r]` tokens at the end of its span, when `gather`, and back otherwise, every token
/// of a span past its row's queries then written as zero (`kernels/attention/stage.py`).
fn stage(
    source: &Tensor,
    target: &mut Tensor,
    queries: &Tensor,
    (span, width): (usize, usize),
    gather: bool,
) -> Result<()> {
    let slots = target.shape()[0];
    if slots == 0 {
        return Ok(());
    }
    let dtype = source.dtype();
    if !gather
        && dtype == DType::Bf16
        && target.dtype() == DType::Bf16
        && span > 1
        && source.strides().last() == Some(&1)
        && target.strides().last() == Some(&1)
        && crate::triton::capability_at_least(9, 0)?
    {
        let (kernel_name, grid) = if slots >= 128 && width >= 1024 {
            (
                "hlse_unstage_w4_bf16",
                Grid::new([slots, width.div_ceil(1024), 1]),
            )
        } else {
            (
                "hlse_unstage_bf16",
                Grid::new([slots, width.div_ceil(256), 1]),
            )
        };
        let module = compute::module(FUSED_ATTENTION, &[("KERNEL", Value::Text(kernel_name))])?;
        let (source_stride, target_stride) = (source.strides()[0], target.strides()[0]);
        let (span_mul, span_shift) = fast_div_u31(span);
        return compute::launch(
            &module,
            grid,
            &mut [
                Arg::Read(source),
                Arg::Read(queries),
                Arg::Write(target),
                Arg::from(source_stride),
                Arg::from(target_stride),
                Arg::from(word("stage", "width", width)?),
                Arg::from(word("stage", "span", span)?),
                Arg::from(span_mul),
                Arg::from(span_shift),
            ],
        );
    }
    let block = width.next_power_of_two().min(STAGE_BLOCK);
    let module = compute::module(
        STAGE,
        &[
            ("source_ptr", ptr_unaligned(dtype)),
            ("target_ptr", ptr_unaligned(dtype)),
            ("queries_ptr", I32_PTR_UNALIGNED),
            ("source_row_stride", I64_ARG),
            ("target_row_stride", I64_ARG),
            ("span", I32_ARG),
            ("width", I32_ARG),
            ("GATHER", Value::Bool(gather)),
            ("BLOCK", Value::from(block)),
            ("num_warps", Value::Integer(4)),
        ],
    )?;
    let (source_stride, target_stride) = (source.strides()[0], target.strides()[0]);
    compute::launch(
        &module,
        Grid::new([slots, width.div_ceil(block), 1]),
        &mut [
            Arg::Read(source),
            Arg::Write(target),
            Arg::Read(queries),
            Arg::from(source_stride),
            Arg::from(target_stride),
            Arg::from(span),
            Arg::from(width),
        ],
    )
}

/// `query` attended on trtllm-gen's FMHA kernels into `out`, for a cache of the queries' own
/// 16-bit type: the context kernels over a packed step's offsets, the generation kernels over a
/// step of one stride, `span` queries a row aligned to the end of its keys (a decode's one, or
/// a verification's staged span).
fn launch_trtllm(
    query: &Tensor,
    (keys, values): (&mut Pages, &Pages),
    coords: Coords<'_>,
    extents: Extents,
    scale: f32,
    out: &mut Tensor,
) -> Result<()> {
    let phase = match extents.span {
        0 => Phase::Prefill,
        _ => Phase::Decode,
    };
    let dtype = query.dtype();
    // The page table goes to trtllm-gen's kernels as it is (`entry.cu`). An entry that names no
    // page (`u32::MAX`, the arena's `NO_PAGE`) is -1 there; the kernels address pages through
    // their tensor maps, whose out-of-bounds tiles read as zeros, so such an entry is never
    // dereferenced: a probe of the BF16 prefill over arena-strided planes with -1 inside a row's
    // keys ran clean under memcheck and read nothing before the arena. Its keys attend as zero
    // vectors rather than as none, unlike the Triton programs, which skip them. Only a padding or
    // idle row states keys past its named pages, and its output is discarded.
    //
    // The generation kernels a decode runs take the causal mask whatever the call's: one query
    // token per row sees the same keys under either. Power-of-two pages >= 128 share the
    // dynamic-page cubins keyed by `mNumTokensPerPage = 128` while passing the actual `extents.page`
    // at runtime.
    //
    // A window selects the library's sliding-window kernels (`SlidingOrChunkedCausal`), a
    // module of its own, and reaches them at run time as their left reach, the keys before a
    // query's own it sees (`window - 1`; -1 for none). Those kernels skip every key tile wholly
    // before a query tile's earliest window, so the window bounds what they read; a tile they
    // read that begins before the window (in a block the context released, whose entry names
    // no page) is masked whole.
    let windowed = coords.window > 0;
    let cache_dtype = keys.blocks.dtype();
    let out_dtype = out.dtype();
    let mut constants = vec![
        ("phase", Value::Text(phase.name())),
        ("dtype", Value::Text(abi_dtype_name(dtype))),
        ("kv_dtype", Value::Text(abi_dtype_name(cache_dtype))),
        ("head_dim", Value::from(extents.head_dim)),
        ("page", Value::from(extents.page.min(128))),
        ("causal", Value::Bool(true)),
        ("windowed", Value::Bool(windowed)),
    ];
    if out_dtype != dtype {
        constants.push(("out_dtype", Value::Text(abi_dtype_name(out_dtype))));
    }
    let module = compute::module(TRTLLM, &constants)?;
    let window_left = if windowed {
        coords.window as i64 - 1
    } else {
        -1
    };

    // A decode's rows hold `span` queries each at one stride and pass no offsets; a prefill's
    // longest row is known only from its offsets on the device, which the packed token count
    // bounds.
    let (offsets, max_q_len) = match phase {
        Phase::Prefill => (Arg::Read(coords.offsets), extents.tokens),
        Phase::Decode => (Arg::from(0), extents.span),
    };
    let (query_strides, out_strides) = (query.strides(), out.strides());
    let plane_strides = keys.blocks.strides();
    let num_pages = keys.blocks.shape()[0];
    let workspace: usize = keys.workspace.shape().iter().product();
    let codes = [dtype, keys.blocks.dtype(), out.dtype()].map(native_dtype_code);

    compute::launch(
        &module,
        Grid::linear(1),
        &mut [
            Arg::Write(out),
            Arg::Read(query),
            Arg::Read(&keys.blocks),
            Arg::Read(&values.blocks),
            Arg::from(0),
            Arg::from(0),
            Arg::Write(&mut keys.workspace),
            Arg::Read(&keys.tables),
            Arg::Read(coords.lengths),
            offsets,
            Arg::from(extents.rows),
            Arg::from(extents.tokens),
            Arg::from(max_q_len),
            Arg::from(extents.max_pages * extents.page),
            Arg::from(num_pages),
            Arg::from(extents.page),
            Arg::from(extents.q_heads),
            Arg::from(extents.kv_heads),
            Arg::from(extents.head_dim),
            Arg::from(query_strides[0]),
            Arg::from(query_strides[1]),
            Arg::from(plane_strides[0]),
            Arg::from(plane_strides[1]),
            Arg::from(plane_strides[2]),
            Arg::from(out_strides[0]),
            Arg::from(out_strides[1]),
            Arg::from(scale),
            Arg::from(window_left),
            Arg::from(1),
            Arg::from(workspace),
            Arg::from(codes[0]),
            Arg::from(codes[1]),
            Arg::from(codes[2]),
            Arg::from(phase as usize),
        ],
    )
}

/// The prefill program's tiles for `q_heads` query heads over `kv_heads` key-value heads of
/// `head_dim`: `(BLOCK_Q, GROUP_PAD, TILE)`, as `prefill_tiles` of `paged_attention.py` states
/// them. `GROUP_PAD` is the head group rounded up to a power of two, `BLOCK_Q` the query tokens
/// of one program, `TILE` the keys one iteration reads.
fn prefill_tiles(q_heads: usize, kv_heads: usize, head_dim: usize) -> (usize, usize, usize) {
    let group_pad = (q_heads / kv_heads).next_power_of_two();
    let rows = (TILE_ELEMENTS / head_dim).clamp(16, TILE_ROWS);
    (
        (rows / group_pad).max(1),
        group_pad,
        (KEY_TILE_ELEMENTS / head_dim).max(16),
    )
}

/// `query` attended on this package's Triton programs into `out`: any cache whose element the
/// programs widen to FP32 (E4M3 with one scale per block, BF16, F16, F32), causally.
///
/// **Two programs of one module.** A step of one query a row runs one decode program per
/// (row, query head) along the row's table; any other runs one prefill program per tile of a
/// row's query tokens and one key-value head, places each row's queries at the end of its keys,
/// masks each at its own key, and writes zero to the tokens no row's queries hold.
fn launch_triton<'p>(
    query: &'p Tensor,
    (keys, values): (&'p Pages, &'p Pages),
    coords: Coords<'p>,
    (key_scale, value_scale): (Option<&'p Tensor>, Option<&'p Tensor>),
    extents: Extents,
    scale: f32,
    out: &mut Tensor,
) -> Result<()> {
    const OPERATOR: &str = "paged_attention";

    let cache = keys.blocks.dtype();
    let quantized = match cache {
        DType::Fp8 => true,
        DType::Bf16 | DType::F16 | DType::F32 => false,
        other => {
            return Err(Error::new(format!(
                "{OPERATOR}: the Triton programs read an E4M3, BF16, F16 or F32 page, and the \
                 cache is {other:?}"
            )));
        }
    };
    let out_bf16 = match out.dtype() {
        DType::Bf16 => true,
        DType::F16 => false,
        other => {
            return Err(Error::new(format!(
                "{OPERATOR}: the Triton programs write BF16 or F16, and the output is {other:?}"
            )));
        }
    };
    if !matches!(query.dtype(), DType::Bf16 | DType::F16) {
        return Err(Error::new(format!(
            "{OPERATOR}: the Triton programs read BF16 or F16 queries, not {:?}",
            query.dtype()
        )));
    }
    for extent in [extents.head_dim, extents.page] {
        if !extent.is_power_of_two() {
            return Err(Error::new(format!(
                "{OPERATOR}: the Triton programs range over the head and the page in powers of \
                 two: a head of {} and a page of {}",
                extents.head_dim, extents.page
            )));
        }
    }

    let group = extents.q_heads / extents.kv_heads;
    let decode = extents.span == 1;
    // A prefill's tile loads move whole vectors of sixteen-byte-aligned views; a decode states
    // no alignment.
    let typed = |dtype: DType| {
        if decode {
            ptr_unaligned(dtype)
        } else {
            ptr(dtype)
        }
    };
    let table_pointer = if decode { I32_PTR_UNALIGNED } else { I32_PTR };

    let mut constants: Vec<Constant> = vec![
        ("out_ptr", typed(out.dtype())),
        ("query_ptr", typed(query.dtype())),
        ("key_ptr", typed(cache)),
        ("value_ptr", typed(cache)),
        ("key_scale_ptr", F32_PTR_UNALIGNED),
        ("value_scale_ptr", F32_PTR_UNALIGNED),
        ("page_table_ptr", table_pointer.clone()),
        ("seq_lens_ptr", table_pointer.clone()),
    ];
    if !decode {
        constants.extend([
            ("cum_seq_lens_q_ptr", I32_PTR_UNALIGNED),
            ("queries_ptr", I32_PTR_UNALIGNED),
        ]);
    }
    let strides = [
        "q_stride_tokens",
        "q_stride_heads",
        "q_stride_dim",
        "k_stride_pages",
        "k_stride_tokens",
        "k_stride_heads",
        "k_stride_dim",
        "v_stride_pages",
        "v_stride_tokens",
        "v_stride_heads",
        "v_stride_dim",
        "o_stride_tokens",
        "o_stride_heads",
        "o_stride_dim",
        "max_pages",
        "page_size",
    ];
    constants.extend(strides.map(|name| (name, I32_ARG)));
    constants.extend([
        ("softmax_scale", F32_ARG),
        ("HEAD_DIM", Value::from(extents.head_dim)),
        ("PAGE", Value::from(extents.page)),
        ("GROUP", Value::from(group)),
        ("QUANTIZED", Value::Bool(quantized)),
        ("OUT_BF16", Value::Bool(out_bf16)),
        // A compile-time window: each window a module of its own, and the unbounded one (zero)
        // free of the window's bounds and masks.
        ("WINDOW", Value::from(coords.window)),
    ]);

    let grid = if decode {
        // A `[page, head_dim]` block takes eight warps from 8192 elements, four below.
        let warps: i64 = if extents.page * extents.head_dim >= 8192 {
            8
        } else {
            4
        };
        constants.extend([
            ("num_warps", Value::Integer(warps)),
            ("num_stages", Value::Integer(DECODE_STAGES)),
        ]);
        Grid::new([extents.rows, extents.q_heads, 1])
    } else {
        let (block_q, group_pad, tile) =
            prefill_tiles(extents.q_heads, extents.kv_heads, extents.head_dim);
        // The query and cache types one 16-bit type holds exactly are multiplied on the tensor
        // cores (`TENSOR_CORE_PAIRS`), with the scores in F16 for F16 queries.
        let tensor_cores = matches!(
            (query.dtype(), cache),
            (DType::Bf16, DType::Fp8 | DType::Bf16) | (DType::F16, DType::Fp8)
        );
        constants.extend([
            ("max_q_len", I32_ARG),
            ("packed", I32_ARG),
            ("tokens", I32_ARG),
            ("rows", I32_ARG),
            ("BLOCK_Q", Value::from(block_q)),
            ("GROUP_PAD", Value::from(group_pad)),
            ("TILE", Value::from(tile)),
            ("TENSOR_CORES", Value::Bool(tensor_cores)),
            ("F16_SCORES", Value::Bool(query.dtype() == DType::F16)),
            ("num_warps", Value::Integer(PREFILL_WARPS)),
            ("num_stages", Value::Integer(PREFILL_STAGES)),
        ]);
        // One program per query tile and key-value head. The rows' lengths are known only on
        // the device, so the first axis counts the tiles any split of `tokens` among `rows`
        // rows can need (`cdiv(tokens, BLOCK_Q) + rows`); a program whose number no row's tile
        // takes returns at once.
        Grid::new([
            extents.tokens.div_ceil(block_q) + extents.rows,
            extents.kv_heads,
            1,
        ])
    };
    let module = compute::module(if decode { DECODE } else { PREFILL }, &constants)?;

    // The program's arguments in its parameter order: a prefill's row offsets and query counts
    // come straight after the lengths, its row bound, pack flag, token and row counts after the
    // scale. A dense page's scale pointers are null, which its programs never read.
    let strides: Vec<usize> = [
        query.strides(),
        keys.blocks.strides(),
        values.blocks.strides(),
        out.strides(),
    ]
    .concat();
    let scale_pointer = |scale: Option<&'p Tensor>| match scale {
        Some(scale) => Arg::Read(scale),
        None => Arg::from(0),
    };
    let mut arguments = vec![
        Arg::Write(out),
        Arg::Read(query),
        Arg::Read(&keys.blocks),
        Arg::Read(&values.blocks),
        scale_pointer(key_scale),
        scale_pointer(value_scale),
        Arg::Read(&keys.tables),
        Arg::Read(coords.lengths),
    ];
    if !decode {
        arguments.extend([Arg::Read(coords.offsets), Arg::Read(coords.queries)]);
    }
    arguments.extend(strides.into_iter().map(Arg::from));
    arguments.extend([
        Arg::from(extents.max_pages),
        Arg::from(extents.page),
        Arg::from(scale),
    ]);
    if !decode {
        // A packed step's rows are its offsets'; a step of one stride lays each row over the
        // span, its queries stated per row.
        let (max_q_len, packed) = match extents.span {
            0 => (extents.tokens, 1),
            span => (span, 0),
        };
        arguments.extend([
            Arg::from(max_q_len),
            Arg::from(packed),
            Arg::from(extents.tokens),
            Arg::from(extents.rows),
        ]);
    }
    compute::launch(&module, grid, &mut arguments)
}

/// The rows of a program's tile of `width`-element FP32 rows: as many as
/// [`INDEXED_TILE_ELEMENTS`] holds, between sixteen and `most`.
fn indexed_rows(width: usize, most: usize) -> usize {
    (INDEXED_TILE_ELEMENTS / width).clamp(16, most)
}

/// A program extent: `value` rounded up to a power of two, at least sixteen, as a product's
/// tile takes it.
fn padded(value: usize) -> usize {
    value.next_power_of_two().max(16)
}

/// Checks the columns both indexed operators address a request's blocks by, the lent block
/// tables and `entry`, the `[tokens]` U32 table row of each token. Returns the tables' width.
fn indexed_table(operator: &str, pages: &Pages, entry: &Tensor, tokens: usize) -> Result<usize> {
    let [_, max_pages] = pages.tables.shape()[..] else {
        return Err(Error::new(format!(
            "{operator}: the block tables are {:?}, [rows, width] expected",
            pages.tables.shape()
        )));
    };
    contiguous(operator, "block tables", &pages.tables, DType::U32)?;
    column(operator, "entries", entry, tokens)?;
    if max_pages == 0 {
        return Err(Error::new(format!("{operator}: block tables of no blocks")));
    }
    Ok(max_pages)
}

/// Writes the step's keys and values into the layer's [`KEYS`] and [`VALUES`] ([`write`]).
struct BuiltinKvWrite {
    tactic: AttentionTactic,
}

impl Kernel<KvWrite> for BuiltinKvWrite {
    fn launch(&self, a: KvWriteArgs<'_>) -> Result<()> {
        const NAME: &str = "kv_write";

        let mut keys = context::pages(a.present, a.layer, KEYS)?;
        let mut values = context::pages(a.present, a.layer, VALUES)?;
        let tokens = a.key.shape().first().copied().unwrap_or(0);
        let placed = (
            stated(a.lengths, &values.lengths),
            stated(a.offsets, &values.offsets),
            stated(a.queries, &values.queries),
        );
        let slots = owned(NAME, a.slots, &keys, placed, tokens)?;
        let ahead = a.offsets.is_bound();
        write(
            NAME,
            self.tactic,
            (a.key, a.value),
            &mut keys,
            &mut values,
            &slots,
            ahead,
        )
    }

    /// Whether [`write`] under `self.tactic` keeps a verification's drafts in the step's entries
    /// ([`KeptEntries`]): true for every E4M3 cache written with per-page scales, false for
    /// unit-scale E4M3 (trtllm-gen) or 16/32-bit caches.
    fn query(&self, kind: &str, input: &[u8]) -> Result<Option<Vec<u8>>> {
        answer_query::<KeptEntries>(kind, input, |a: KeptEntriesArgs| {
            let Some(&head_dim) = a.extents.last() else {
                return Err(Error::new(
                    "kept_entries: a field of no extents, [..heads, head_dim] expected",
                ));
            };
            if a.cache != DType::Fp8 {
                return Ok(false);
            }

            let (capability, _) = compute::properties()?.capability;
            let unit = trtllm_unit_fp8(self.tactic, capability, a.rows, a.cache, head_dim, a.page);
            Ok(!unit)
        })
    }
}

/// Writes the step's keys and values into the layer's [`KEYS`] and [`VALUES`], then attends the
/// step's queries over the positions each row holds with the programs `tactic` selects
/// ([`write`], [`attend`]).
struct BuiltinPagedAttention {
    tactic: AttentionTactic,
}

impl Kernel<PagedAttention> for BuiltinPagedAttention {
    fn launch(&self, a: PagedAttentionArgs<'_>) -> Result<()> {
        const NAME: &str = "paged_attention";

        let mut keys = context::pages(a.present, a.layer, KEYS)?;
        let mut values = context::pages(a.present, a.layer, VALUES)?;
        let tokens = a.key.shape().first().copied().unwrap_or(0);
        let placed = (
            stated(a.lengths, &values.lengths),
            stated(a.offsets, &values.offsets),
            stated(a.queries, &values.queries),
        );
        let slots = owned(NAME, a.slots, &keys, placed, tokens)?;
        let ahead = a.offsets.is_bound();
        write(
            NAME,
            self.tactic,
            (a.key, a.value),
            &mut keys,
            &mut values,
            &slots,
            ahead,
        )?;
        let coords = Coords {
            lengths: stated(a.lengths, &values.lengths),
            offsets: stated(a.offsets, &values.offsets),
            queries: stated(a.queries, &values.queries),
            slots: &slots,
            span: if a.span == DEFAULT_SPAN {
                keys.span
            } else {
                a.span
            },
            max_kv_len: a.max_kv_len,
            window: a.window,
        };
        attend(
            NAME,
            (self.tactic, false),
            (a.query, a.out),
            (&mut keys, &values),
            coords,
            a.scale,
        )
    }
}

/// Attends pre-staged queries over keys and values already written into `present`, skipping
/// `kv_write` and query staging copies, and optionally un-staging verification outputs.
struct BuiltinStagedAttention {
    tactic: AttentionTactic,
}

impl Kernel<StagedAttention> for BuiltinStagedAttention {
    fn launch(&self, a: StagedAttentionArgs<'_>) -> Result<()> {
        const NAME: &str = "staged_attention";

        let mut keys = context::pages(a.present, a.layer, KEYS)?;
        let values = context::pages(a.present, a.layer, VALUES)?;
        let slots = if a.slots.is_bound() {
            a.slots.narrow(0, 0, a.slots.len())?
        } else {
            keys.slots.narrow(0, 0, keys.slots.len())?
        };
        let coords = Coords {
            lengths: stated(a.lengths, &values.lengths),
            offsets: stated(a.offsets, &values.offsets),
            queries: stated(a.queries, &values.queries),
            slots: &slots,
            span: if a.span == DEFAULT_SPAN {
                keys.span
            } else {
                a.span
            },
            max_kv_len: a.max_kv_len,
            window: a.window,
        };
        let (tokens, q_heads, head_dim) = heads_of(NAME, "queries", a.query)?;
        let (capability, _) = compute::properties()?.capability;
        let needs_unstage = a.unstage
            && coords.span > 1
            && self.tactic == AttentionTactic::Trtllm
            && trtllm_matches(
                capability,
                (a.query.dtype(), keys.blocks.dtype(), a.out.dtype()),
                head_dim,
                keys.page,
                Phase::Decode,
            );
        if needs_unstage {
            if a.out.shape() != a.query.shape() {
                return Err(Error::new(format!(
                    "{NAME}: the output is {:?}, the queries' {:?} expected",
                    a.out.shape(),
                    a.query.shape()
                )));
            }
            heads_of(NAME, "output", a.out)?;
            let width = q_heads * head_dim;
            if a.out.dtype() == DType::Bf16
                && a.out.strides()[1] == head_dim
                && a.out.strides()[2] == 1
                && tokens.is_multiple_of(coords.span)
            {
                attend(
                    NAME,
                    (self.tactic, true),
                    (a.query, a.out),
                    (&mut keys, &values),
                    coords,
                    a.scale,
                )?;
                let rows = tokens / coords.span;
                if rows == 0 {
                    return Ok(());
                }
                let module = compute::module(
                    FUSED_ATTENTION,
                    &[("KERNEL", Value::Text("hlse_unstage_inplace_bf16"))],
                )?;
                let row_stride = a.out.strides()[0];
                return compute::launch(
                    &module,
                    Grid::new([rows, width.div_ceil(1024), 1]),
                    &mut [
                        Arg::Write(a.out),
                        Arg::Read(coords.queries),
                        Arg::from(row_stride),
                        Arg::from(word(NAME, "width", width)?),
                        Arg::from(word(NAME, "span", coords.span)?),
                    ],
                );
            }
            let mut staged_out = Tensor::temporary(&[tokens, q_heads, head_dim], a.out.dtype());
            attend(
                NAME,
                (self.tactic, true),
                (a.query, &mut staged_out),
                (&mut keys, &values),
                coords,
                a.scale,
            )?;
            return stage(
                &staged_out,
                a.out,
                coords.queries,
                (coords.span, width),
                false,
            );
        }
        attend(
            NAME,
            (self.tactic, true),
            (a.query, a.out),
            (&mut keys, &values),
            coords,
            a.scale,
        )
    }
}

/// Selects the `fused_attention.cu` `head_dim=128` `rope_kv_stage` kernel symbol from its
/// `(owned, weight_f32, unit_fp8, query_fp8, tier)` coordinates.
fn rope_kv_stage_128_kernel(
    owned: bool,
    weight_f32: bool,
    unit_fp8: bool,
    query_fp8: bool,
    tier: u8,
) -> &'static str {
    macro_rules! tiers {
        ($prefix:expr) => {
            [
                $prefix,
                concat!($prefix, "_w4"),
                concat!($prefix, "_v16_w4"),
            ]
        };
    }
    macro_rules! weights {
        ($owned:literal) => {
            [
                [
                    tiers!(concat!("hlse_rope_kv_stage_128", $owned, "_bf16w_bf16kv")),
                    tiers!(concat!("hlse_rope_kv_stage_128", $owned, "_bf16w_fp8kv")),
                    tiers!(concat!(
                        "hlse_rope_kv_stage_128",
                        $owned,
                        "_bf16w_fp8kv_fp8q"
                    )),
                ],
                [
                    tiers!(concat!("hlse_rope_kv_stage_128", $owned, "_f32w_bf16kv")),
                    tiers!(concat!("hlse_rope_kv_stage_128", $owned, "_f32w_fp8kv")),
                    tiers!(concat!(
                        "hlse_rope_kv_stage_128",
                        $owned,
                        "_f32w_fp8kv_fp8q"
                    )),
                ],
            ]
        };
    }
    const TABLE: [[[[&str; 3]; 3]; 2]; 2] = [weights!(""), weights!("_owned")];
    let cache = match (unit_fp8, query_fp8) {
        (false, _) => 0,
        (true, false) => 1,
        (true, true) => 2,
    };
    TABLE[usize::from(owned)][usize::from(weight_f32)][cache][usize::from(tier.min(2))]
}

/// Selects the `fused_attention.cu` `head_dim=128` multi-layer `rope_kv_write` kernel symbol.
fn rope_kv_write_multi_128_kernel(weight_f32: bool, unit_fp8: bool, tier: u8) -> &'static str {
    macro_rules! tiers {
        ($prefix:literal) => {
            [
                $prefix,
                concat!($prefix, "_w4"),
                concat!($prefix, "_v16_w4"),
            ]
        };
    }
    const TABLE: [[[&str; 3]; 2]; 2] = [
        [
            tiers!("hlse_rope_kv_write_multi_128_bf16w_bf16kv"),
            tiers!("hlse_rope_kv_write_multi_128_bf16w_fp8kv"),
        ],
        [
            tiers!("hlse_rope_kv_write_multi_128_f32w_bf16kv"),
            tiers!("hlse_rope_kv_write_multi_128_f32w_fp8kv"),
        ],
    ];
    TABLE[usize::from(weight_f32)][usize::from(unit_fp8)][usize::from(tier.min(2))]
}

/// Fuses Q/K per-head RMSNorm + optional RoPE (split-half or adjacent-pair) + paged KV cache write
/// + verification query staging into a single PDL CUDA kernel, with an exact fallback.
struct BuiltinRopeKvStage {
    tactic: AttentionTactic,
}

impl Kernel<RopeKvStage> for BuiltinRopeKvStage {
    fn launch(&self, a: RopeKvStageArgs<'_>) -> Result<()> {
        const NAME: &str = "rope_kv_stage";

        let (tokens, kv_heads, head_dim) = heads_of(NAME, "key", a.key)?;
        let (v_tokens, v_heads, v_dim) = heads_of(NAME, "value", a.value)?;
        if v_tokens != tokens || v_heads != kv_heads || v_dim != head_dim {
            return Err(Error::new(format!(
                "{NAME}: mismatched shapes key={:?}, value={:?}",
                a.key.shape(),
                a.value.shape()
            )));
        }
        let has_query = a.query.is_bound();
        let q_heads = if has_query {
            let (q_tokens, qh, q_dim) = heads_of(NAME, "query", a.query)?;
            if q_tokens != tokens || q_dim != head_dim {
                return Err(Error::new(format!(
                    "{NAME}: mismatched shapes query={:?}, key={:?}, value={:?}",
                    a.query.shape(),
                    a.key.shape(),
                    a.value.shape()
                )));
            }
            if !a.query_weight.is_bound() {
                return Err(Error::new(format!(
                    "{NAME}: query_weight must be bound when query is present"
                )));
            }
            qh
        } else {
            0
        };
        let has_rope = match (a.cos.is_bound(), a.sin.is_bound()) {
            (true, true) => true,
            (false, false) => false,
            _ => {
                return Err(Error::new(format!(
                    "{NAME}: the cosine and sine factors are bound together or not at all"
                )));
            }
        };
        let mut out_opt = a.out;
        if tokens == 0 {
            if has_query
                && let Some(out) = out_opt.as_deref_mut()
                && !out.is_bound()
            {
                *out = Tensor::temporary(&[0, q_heads, head_dim], a.query.dtype());
            }
            return Ok(());
        }
        if has_query && out_opt.is_none() {
            return Err(Error::new(format!(
                "{NAME}: out must be provided when query is present"
            )));
        }

        let mut keys = context::pages(a.present, a.layer, KEYS)?;
        let mut values = context::pages(a.present, a.layer, VALUES)?;
        let (page, cache_kv_heads, cache_dim) = plane_of(NAME, "keys", &keys)?;
        if plane_of(NAME, "values", &values)? != (page, cache_kv_heads, cache_dim)
            || (cache_kv_heads, cache_dim) != (kv_heads, head_dim)
        {
            return Err(Error::new(format!(
                "{NAME}: KV heads ({kv_heads}, {head_dim}) do not match cache planes {:?} / {:?}",
                keys.blocks.shape(),
                values.blocks.shape()
            )));
        }
        flags(NAME, "keys", &keys)?;
        flags(NAME, "values", &values)?;
        scale_of(NAME, "keys", &keys)?;
        scale_of(NAME, "values", &values)?;
        let placed = (
            stated(a.lengths, &values.lengths),
            stated(a.offsets, &values.offsets),
            stated(a.queries, &values.queries),
        );
        let check_slots = a.slots.is_bound();

        let effective_span = if a.span == DEFAULT_SPAN {
            keys.span
        } else {
            a.span
        };
        let pairs = if has_rope { a.cos.width() } else { 0 };
        let (capability, _) = compute::properties()?.capability;
        let cache_dtype = keys.blocks.dtype();
        let unit_fp8 = trtllm_unit_fp8(
            self.tactic,
            capability,
            a.key.dtype(),
            cache_dtype,
            head_dim,
            page,
        );
        // Emit unit-scale FP8 E4M3 queries when trtllm-gen serves `(E4M3 Q, E4M3 KV, BF16 O)`
        // in both prefill and decode so every subsequent `StagedAttention` call stays on native
        // FP8 Tensor Core FMHA (`QkvE4m3OBfloat16`, Kv256 tiles) without a Triton fallback.
        let fp8_q_ok = has_query
            && head_dim == 128
            && unit_fp8
            && trtllm_matches(
                capability,
                (DType::Fp8, DType::Fp8, DType::Bf16),
                head_dim,
                page,
                Phase::Prefill,
            )
            && trtllm_matches(
                capability,
                (DType::Fp8, DType::Fp8, DType::Bf16),
                head_dim,
                page,
                Phase::Decode,
            );
        let query_fp8 = match out_opt.as_deref() {
            Some(out) if out.is_bound() => out.dtype() == DType::Fp8 && fp8_q_ok,
            _ => fp8_q_ok,
        };
        let stage_span = if has_query
            && effective_span > 1
            && self.tactic == AttentionTactic::Trtllm
            && trtllm_matches(
                capability,
                (
                    if query_fp8 {
                        DType::Fp8
                    } else {
                        a.query.dtype()
                    },
                    cache_dtype,
                    a.query.dtype(),
                ),
                head_dim,
                page,
                Phase::Decode,
            ) {
            effective_span
        } else {
            0
        };

        let cache_strides = keys.blocks.strides();
        let q_stride = if has_query { a.query.strides()[0] } else { 0 };
        let k_stride = a.key.strides()[0];
        let v_stride = a.value.strides()[0];
        let staged_q_dtype = if query_fp8 { DType::Fp8 } else { DType::Bf16 };
        let out_contig = match out_opt.as_deref() {
            None => !has_query,
            Some(out) => {
                !out.is_bound()
                    || (out.shape() == [tokens, q_heads, head_dim]
                        && out.dtype() == staged_q_dtype
                        && out.strides() == contiguous_strides(&[tokens, q_heads, head_dim]))
            }
        };

        let rope_ok_128 = !has_rope
            || (a.cos.dtype() == DType::F32
                && a.sin.dtype() == DType::F32
                && a.cos.shape() == [tokens, pairs]
                && a.sin.shape() == [tokens, pairs]
                && a.cos.strides() == [pairs, 1]
                && a.sin.strides() == [pairs, 1]
                && pairs > 0
                && 2 * pairs <= 128
                && (a.interleaved || pairs.is_multiple_of(4)));

        let query_ok_128 = !has_query
            || (a.query.dtype() == DType::Bf16
                && a.query_weight.dtype() == a.key_weight.dtype()
                && a.query_weight.shape() == [128]
                && a.query_weight.strides() == [1]
                && q_stride.is_multiple_of(4));

        let num_pages = keys.blocks.shape()[0].min(values.blocks.shape()[0]);
        let fast_128 = capability >= 9
            && head_dim == 128
            && query_ok_128
            && a.key.dtype() == DType::Bf16
            && a.value.dtype() == DType::Bf16
            && matches!(a.key_weight.dtype(), DType::F32 | DType::Bf16)
            && a.key_weight.shape() == [128]
            && a.key_weight.strides() == [1]
            && rope_ok_128
            && (cache_dtype == DType::Bf16 || unit_fp8)
            && values.blocks.dtype() == cache_dtype
            && values.blocks.strides() == cache_strides
            && k_stride.is_multiple_of(4)
            && v_stride.is_multiple_of(4)
            && cache_strides[0].is_multiple_of(4)
            && cache_strides[1].is_multiple_of(4)
            && cache_strides[2].is_multiple_of(4)
            && num_pages
                .checked_mul(page)
                .is_some_and(|s| s <= i64::MAX as usize)
            && out_contig;

        if fast_128 {
            let owned_dims = if check_slots {
                Some(validate_owned_tables(NAME, a.slots, &keys, placed, tokens)?)
            } else {
                slot_column(NAME, "slots", &keys.slots, tokens)?;
                None
            };
            let mut allocated = if has_query && !out_opt.as_deref().is_some_and(Tensor::is_bound) {
                Some(Tensor::temporary(&[tokens, q_heads, 128], staged_q_dtype))
            } else {
                None
            };
            let weight_f32 = a.key_weight.dtype() == DType::F32;
            let rope_mode: usize = if !has_rope {
                0
            } else if a.interleaved {
                2
            } else {
                1
            };
            let v16_ok = tokens >= 256
                && (!has_query || q_stride.is_multiple_of(8))
                && k_stride.is_multiple_of(8)
                && v_stride.is_multiple_of(8)
                && cache_strides[0].is_multiple_of(8)
                && cache_strides[1].is_multiple_of(8)
                && cache_strides[2].is_multiple_of(8)
                && (!has_rope
                    || (a.interleaved && pairs.is_multiple_of(4))
                    || (!a.interleaved && pairs.is_multiple_of(8)));
            // 3 tiers: 1-warp/32-lane (`tokens < 64`), 4-warp/32-lane (`64..256`), and
            // 4-warp/16-lane (`tokens >= 256`, 8 tokens/CTA with 256-bit weight & 128-bit IO).
            let tier: u8 = if v16_ok {
                2
            } else if tokens >= 64 {
                1
            } else {
                0
            };
            let kernel_name =
                rope_kv_stage_128_kernel(check_slots, weight_f32, unit_fp8, query_fp8, tier);
            let grid = match tier {
                2 => Grid::new([tokens.div_ceil(8), q_heads + kv_heads, 1]),
                1 => Grid::new([tokens.div_ceil(4), q_heads + kv_heads, 1]),
                _ => Grid::new([tokens, q_heads + kv_heads, 1]),
            };
            let module = compute::module(
                FUSED_ATTENTION,
                &[
                    ("KERNEL", Value::Text(kernel_name)),
                    ("ROPE_MODE", Value::Integer(rope_mode as i64)),
                    ("CENTRED", Value::Integer(i64::from(a.centred))),
                ],
            )?;
            let Pages {
                blocks: ref mut key_blocks,
                written: ref mut key_written,
                scales: ref mut key_scales,
                tables: ref key_tables,
                writable: ref key_writable,
                slots: ref key_slots,
                ..
            } = keys;
            let Pages {
                blocks: ref mut value_blocks,
                written: ref mut value_written,
                scales: ref mut value_scales,
                queries: ref value_queries,
                offsets: ref value_offsets,
                lengths: ref value_lengths,
                ..
            } = values;
            let queries_col = stated(a.queries, value_queries);
            let slots_col = if check_slots { a.slots } else { key_slots };
            let (query_arg, query_weight_arg, staged_q_arg) = if has_query {
                let staged_q = match allocated.as_mut() {
                    Some(tmp) => tmp,
                    None => out_opt.as_deref_mut().ok_or_else(|| {
                        Error::new(format!("{NAME}: missing query output for bound query"))
                    })?,
                };
                (
                    Arg::Read(a.query),
                    Arg::Read(a.query_weight),
                    Arg::Write(staged_q),
                )
            } else {
                (Arg::from(0), Arg::from(0), Arg::from(0))
            };
            let (cos_arg, sin_arg) = if has_rope {
                (Arg::Read(a.cos), Arg::Read(a.sin))
            } else {
                (Arg::from(0), Arg::from(0))
            };
            let (key_scale_arg, value_scale_arg) = if unit_fp8 {
                (Arg::Write(key_scales), Arg::Write(value_scales))
            } else {
                (Arg::from(0), Arg::from(0))
            };
            let (page_mul, page_shift) = fast_div_u31(page);
            let (span_mul, span_shift) = fast_div_u31(stage_span);
            let mut launch_args = vec![
                query_arg,
                Arg::Read(a.key),
                Arg::Read(a.value),
                query_weight_arg,
                Arg::Read(a.key_weight),
                cos_arg,
                sin_arg,
                Arg::Read(queries_col),
                Arg::Read(slots_col),
                staged_q_arg,
                Arg::Write(key_blocks),
                Arg::Write(value_blocks),
                Arg::Write(key_written),
                Arg::Write(value_written),
                key_scale_arg,
                value_scale_arg,
                Arg::from(q_stride),
                Arg::from(k_stride),
                Arg::from(v_stride),
                Arg::from(cache_strides[0]),
                Arg::from(cache_strides[1]),
                Arg::from(cache_strides[2]),
                Arg::from(num_pages),
                Arg::from(word(NAME, "tokens", tokens)?),
                Arg::from(word(NAME, "q_heads", q_heads)?),
                Arg::from(word(NAME, "pairs", pairs)?),
                Arg::from(word(NAME, "page", page)?),
                Arg::from(page_mul),
                Arg::from(page_shift),
                Arg::from(word(NAME, "span", stage_span)?),
                Arg::from(span_mul),
                Arg::from(span_shift),
                Arg::from(rope_mode),
                Arg::from(usize::from(a.centred)),
                Arg::from(a.eps),
            ];
            if let Some((table_rows, table_width)) = owned_dims {
                let offsets_col = stated(a.offsets, value_offsets);
                let lengths_col = stated(a.lengths, value_lengths);
                launch_args.extend([
                    Arg::Read(key_tables),
                    Arg::Read(key_writable),
                    Arg::Read(offsets_col),
                    Arg::Read(lengths_col),
                    Arg::from(word(NAME, "table_rows", table_rows)?),
                    Arg::from(table_width),
                ]);
            }
            compute::launch(&module, grid, &mut launch_args)?;
            if let Some(tmp) = allocated
                && let Some(out) = out_opt
            {
                *out = tmp;
            }
            return Ok(());
        }

        let slots = owned(NAME, a.slots, &keys, placed, tokens)?;

        let fast_bf16 = capability >= 9
            && has_query
            && has_rope
            && !a.interleaved
            && a.query.dtype() == DType::Bf16
            && a.key.dtype() == DType::Bf16
            && a.value.dtype() == DType::Bf16
            && a.query_weight.dtype() == DType::Bf16
            && a.key_weight.dtype() == DType::Bf16
            && a.cos.dtype() == DType::F32
            && a.sin.dtype() == DType::F32
            && cache_dtype == DType::Bf16
            && values.blocks.dtype() == DType::Bf16
            && values.blocks.strides() == cache_strides
            && a.query_weight.strides() == [1]
            && a.key_weight.strides() == [1]
            && a.cos.strides() == [pairs, 1]
            && a.sin.strides() == [pairs, 1]
            && head_dim <= 512
            && pairs > 0
            && 2 * pairs <= head_dim;

        if fast_bf16 {
            let out_slot = out_opt.ok_or_else(|| {
                Error::new(format!("{NAME}: missing query output for bound query"))
            })?;
            let mut allocated = if out_slot.is_bound() {
                None
            } else {
                Some(Tensor::temporary(&[tokens, q_heads, head_dim], DType::Bf16))
            };
            let staged_q = match allocated.as_mut() {
                Some(tmp) => tmp,
                None => {
                    if out_slot.shape() != [tokens, q_heads, head_dim]
                        || out_slot.dtype() != DType::Bf16
                    {
                        return Err(Error::new(format!(
                            "{NAME}: out is {:?} of {:?}, [{tokens}, {q_heads}, {head_dim}] bf16 expected",
                            out_slot.shape(),
                            out_slot.dtype()
                        )));
                    }
                    &mut *out_slot
                }
            };
            let fast_256 = head_dim == 256
                && pairs.is_multiple_of(8)
                && pairs <= 128
                && q_stride.is_multiple_of(8)
                && k_stride.is_multiple_of(8)
                && v_stride.is_multiple_of(8)
                && cache_strides[0].is_multiple_of(8)
                && cache_strides[1].is_multiple_of(8)
                && cache_strides[2].is_multiple_of(8);
            let (kernel_name, grid) = if fast_256 && tokens >= 64 && tokens.is_multiple_of(4) {
                (
                    "hlse_rope_kv_stage_256_w4_bf16",
                    Grid::new([tokens / 4, q_heads + kv_heads, 1]),
                )
            } else if fast_256 {
                (
                    "hlse_rope_kv_stage_256_bf16",
                    Grid::new([tokens, q_heads + kv_heads, 1]),
                )
            } else {
                (
                    "hlse_rope_kv_stage_bf16",
                    Grid::new([tokens, q_heads + kv_heads, 1]),
                )
            };
            let module = compute::module(FUSED_ATTENTION, &[("KERNEL", Value::Text(kernel_name))])?;
            let Pages {
                blocks: ref mut key_blocks,
                written: ref mut key_written,
                ..
            } = keys;
            let Pages {
                blocks: ref mut value_blocks,
                written: ref mut value_written,
                queries: ref value_queries,
                ..
            } = values;
            let queries_col = stated(a.queries, value_queries);
            slot_column(NAME, "slots", &slots, tokens)?;
            compute::launch(
                &module,
                grid,
                &mut [
                    Arg::Read(a.query),
                    Arg::Read(a.key),
                    Arg::Read(a.value),
                    Arg::Read(a.query_weight),
                    Arg::Read(a.key_weight),
                    Arg::Read(a.cos),
                    Arg::Read(a.sin),
                    Arg::Read(queries_col),
                    Arg::Read(&slots),
                    Arg::Write(staged_q),
                    Arg::Write(key_blocks),
                    Arg::Write(value_blocks),
                    Arg::Write(key_written),
                    Arg::Write(value_written),
                    Arg::from(q_stride),
                    Arg::from(k_stride),
                    Arg::from(v_stride),
                    Arg::from(cache_strides[0]),
                    Arg::from(cache_strides[1]),
                    Arg::from(cache_strides[2]),
                    Arg::from(word(NAME, "q_heads", q_heads)?),
                    Arg::from(word(NAME, "kv_heads", kv_heads)?),
                    Arg::from(word(NAME, "head_dim", head_dim)?),
                    Arg::from(word(NAME, "pairs", pairs)?),
                    Arg::from(word(NAME, "page", page)?),
                    Arg::from(word(NAME, "span", stage_span)?),
                    Arg::from(usize::from(a.centred)),
                    Arg::from(a.eps),
                ],
            )?;
            if let Some(tmp) = allocated {
                *out_slot = tmp;
            }
            return Ok(());
        }

        // Exact fallback for non-BF16 / scaled-FP8 caches or wide heads.
        let mut q_tmp = if has_query {
            let mut tmp = Tensor::temporary(&[tokens, q_heads, head_dim], a.query.dtype());
            copy(a.query, &mut tmp)?;
            Some(tmp)
        } else {
            None
        };
        let mut k_tmp = Tensor::temporary(&[tokens, kv_heads, head_dim], a.key.dtype());
        copy(a.key, &mut k_tmp)?;
        crate::core::launch_qk_norm_rope(
            NAME,
            (q_tmp.as_mut(), &mut k_tmp),
            Some((a.query_weight, a.key_weight)),
            (a.cos, a.sin),
            a.eps,
            (a.centred, a.interleaved, true),
        )?;
        let ahead = a.offsets.is_bound();
        write(
            NAME,
            self.tactic,
            (&k_tmp, a.value),
            &mut keys,
            &mut values,
            &slots,
            ahead,
        )?;
        if let Some(q_tmp) = q_tmp {
            let out_slot = out_opt.ok_or_else(|| {
                Error::new(format!("{NAME}: missing query output for bound query"))
            })?;
            if stage_span > 1 {
                let queries_col = stated(a.queries, &values.queries);
                if out_slot.is_bound() {
                    stage(
                        &q_tmp,
                        out_slot,
                        queries_col,
                        (stage_span, q_heads * head_dim),
                        true,
                    )?;
                } else {
                    let mut staged =
                        Tensor::temporary(&[tokens, q_heads, head_dim], a.query.dtype());
                    stage(
                        &q_tmp,
                        &mut staged,
                        queries_col,
                        (stage_span, q_heads * head_dim),
                        true,
                    )?;
                    *out_slot = staged;
                }
            } else if out_slot.is_bound() {
                copy(&q_tmp, out_slot)?;
            } else {
                *out_slot = q_tmp;
            }
        }
        Ok(())
    }
}

/// Fuses multi-layer key RMSNorm + optional RoPE + paged KV cache write from one stacked
/// `[tokens, layers * 2 * kv_heads, head_dim]` projection into one PDL launch per 8-layer chunk,
/// with an exact per-layer [`BuiltinRopeKvStage`] fallback.
struct BuiltinRopeKvWrite {
    tactic: AttentionTactic,
}

impl Kernel<RopeKvWrite> for BuiltinRopeKvWrite {
    fn launch(&self, a: RopeKvWriteArgs<'_>) -> Result<()> {
        const NAME: &str = "rope_kv_write";
        const MAX_CHUNK: usize = 8;

        let (tokens, total_heads, head_dim) = heads_of(NAME, "kv", a.kv)?;
        if a.layers == 0 || tokens == 0 {
            return Ok(());
        }
        if a.kv_heads == 0 || total_heads != a.layers * 2 * a.kv_heads {
            return Err(Error::new(format!(
                "{NAME}: kv has {total_heads} heads for {} layers of 2 * {} kv_heads",
                a.layers, a.kv_heads
            )));
        }
        if a.key_weights.shape() != [a.layers, head_dim] || a.key_weights.strides() != [head_dim, 1]
        {
            return Err(Error::new(format!(
                "{NAME}: key_weights is {:?} strides {:?}, contiguous [{}, {head_dim}] expected",
                a.key_weights.shape(),
                a.key_weights.strides(),
                a.layers
            )));
        }
        let has_rope = match (a.cos.is_bound(), a.sin.is_bound()) {
            (true, true) => true,
            (false, false) => false,
            _ => {
                return Err(Error::new(format!(
                    "{NAME}: the cosine and sine factors are bound together or not at all"
                )));
            }
        };
        let pairs = if has_rope { a.cos.width() } else { 0 };
        let rope_ok_128 = !has_rope
            || (a.cos.dtype() == DType::F32
                && a.sin.dtype() == DType::F32
                && a.cos.shape() == [tokens, pairs]
                && a.sin.shape() == [tokens, pairs]
                && a.cos.strides() == [pairs, 1]
                && a.sin.strides() == [pairs, 1]
                && pairs > 0
                && 2 * pairs <= 128
                && (a.interleaved || pairs.is_multiple_of(4)));
        let kv_stride = a.kv.strides()[0];
        let (capability, _) = compute::properties()?.capability;
        let common_fast_128 = capability >= 9
            && head_dim == 128
            && a.kv.dtype() == DType::Bf16
            && matches!(a.key_weights.dtype(), DType::F32 | DType::Bf16)
            && rope_ok_128
            && kv_stride.is_multiple_of(4);

        let fallback_layer = |present: &mut Tensor, offset: usize| -> Result<()> {
            let layer = a.first_layer + offset;
            let k = a.kv.narrow(1, 2 * offset * a.kv_heads, a.kv_heads)?;
            let v = a.kv.narrow(1, (2 * offset + 1) * a.kv_heads, a.kv_heads)?;
            let kw = a.key_weights.narrow(0, offset, 1)?.reshape(&[head_dim])?;
            let unbound = Tensor::unbound();
            BuiltinRopeKvStage {
                tactic: self.tactic,
            }
            .launch(RopeKvStageArgs {
                query: &unbound,
                key: &k,
                value: &v,
                query_weight: &unbound,
                key_weight: &kw,
                cos: a.cos,
                sin: a.sin,
                eps: a.eps,
                centred: a.centred,
                interleaved: a.interleaved,
                past: a.past,
                present,
                layer,
                lengths: &unbound,
                offsets: &unbound,
                queries: &unbound,
                slots: &unbound,
                span: DEFAULT_SPAN,
                out: None,
            })
        };

        if !common_fast_128 {
            for offset in 0..a.layers {
                fallback_layer(a.present, offset)?;
            }
            return Ok(());
        }

        let weight_f32 = a.key_weights.dtype() == DType::F32;
        let rope_mode: usize = if !has_rope {
            0
        } else if a.interleaved {
            2
        } else {
            1
        };

        let mut chunk_start = 0;
        while chunk_start < a.layers {
            let chunk_len = (a.layers - chunk_start).min(MAX_CHUNK);
            let mut key_pages = Vec::with_capacity(chunk_len);
            let mut val_pages = Vec::with_capacity(chunk_len);
            for i in 0..chunk_len {
                let layer = a.first_layer + chunk_start + i;
                key_pages.push(context::pages(a.present, layer, KEYS)?);
                val_pages.push(context::pages(a.present, layer, VALUES)?);
            }

            let (page, cache_kv_heads, cache_dim) = plane_of(NAME, "keys", &key_pages[0])?;
            let cache_dtype = key_pages[0].blocks.dtype();
            let cache_strides = key_pages[0].blocks.strides();
            let num_pages = key_pages[0].blocks.shape()[0].min(val_pages[0].blocks.shape()[0]);
            let unit_fp8 =
                trtllm_unit_fp8(self.tactic, capability, DType::Bf16, cache_dtype, 128, page);

            let mut chunk_fast = (cache_kv_heads, cache_dim) == (a.kv_heads, 128)
                && (cache_dtype == DType::Bf16 || unit_fp8)
                && cache_strides[0].is_multiple_of(4)
                && cache_strides[1].is_multiple_of(4)
                && cache_strides[2].is_multiple_of(4)
                && num_pages
                    .checked_mul(page)
                    .is_some_and(|s| s <= i64::MAX as usize);

            for (kp, vp) in key_pages.iter().zip(val_pages.iter()) {
                flags(NAME, "keys", kp)?;
                flags(NAME, "values", vp)?;
                scale_of(NAME, "keys", kp)?;
                scale_of(NAME, "values", vp)?;
                slot_column(NAME, "slots", &kp.slots, tokens)?;
                let k_plane = plane_of(NAME, "keys", kp)?;
                let v_plane = plane_of(NAME, "values", vp)?;
                if k_plane != (page, a.kv_heads, 128)
                    || v_plane != (page, a.kv_heads, 128)
                    || kp.blocks.dtype() != cache_dtype
                    || vp.blocks.dtype() != cache_dtype
                    || kp.blocks.strides() != cache_strides
                    || vp.blocks.strides() != cache_strides
                    || kp.blocks.shape()[0].min(vp.blocks.shape()[0]) != num_pages
                {
                    chunk_fast = false;
                }
            }

            if !chunk_fast {
                drop((key_pages, val_pages));
                for i in 0..chunk_len {
                    fallback_layer(a.present, chunk_start + i)?;
                }
                chunk_start += chunk_len;
                continue;
            }

            let chunk_kv =
                a.kv.narrow(1, chunk_start * 2 * a.kv_heads, chunk_len * 2 * a.kv_heads)?;
            let chunk_weights = a.key_weights.narrow(0, chunk_start, chunk_len)?;
            let v16_ok = tokens >= 256
                && kv_stride.is_multiple_of(8)
                && cache_strides[0].is_multiple_of(8)
                && cache_strides[1].is_multiple_of(8)
                && cache_strides[2].is_multiple_of(8)
                && (!has_rope
                    || (a.interleaved && pairs.is_multiple_of(4))
                    || (!a.interleaved && pairs.is_multiple_of(8)));
            let tier: u8 = if v16_ok {
                2
            } else if tokens >= 64 {
                1
            } else {
                0
            };
            let kernel_name = rope_kv_write_multi_128_kernel(weight_f32, unit_fp8, tier);
            let grid = match tier {
                2 => Grid::new([tokens.div_ceil(8), chunk_len * a.kv_heads, 1]),
                1 => Grid::new([tokens.div_ceil(4), chunk_len * a.kv_heads, 1]),
                _ => Grid::new([tokens, chunk_len * a.kv_heads, 1]),
            };
            let module = compute::module(
                FUSED_ATTENTION,
                &[
                    ("KERNEL", Value::Text(kernel_name)),
                    ("ROPE_MODE", Value::Integer(rope_mode as i64)),
                    ("CENTRED", Value::Integer(i64::from(a.centred))),
                ],
            )?;
            let (cos_arg, sin_arg) = if has_rope {
                (Arg::Read(a.cos), Arg::Read(a.sin))
            } else {
                (Arg::from(0), Arg::from(0))
            };
            let (kvh_mul, kvh_shift) = fast_div_u31(a.kv_heads);
            let (page_mul, page_shift) = fast_div_u31(page);

            let mut launch_args: Vec<Arg<'_>> = Vec::with_capacity(4 + MAX_CHUNK * 7 + 16);
            launch_args.extend([
                Arg::Read(&chunk_kv),
                Arg::Read(&chunk_weights),
                cos_arg,
                sin_arg,
            ]);
            for (kp, vp) in key_pages.iter_mut().zip(val_pages.iter_mut()) {
                let Pages {
                    blocks: ref mut key_blocks,
                    written: ref mut key_written,
                    scales: ref mut key_scales,
                    slots: ref key_slots,
                    ..
                } = *kp;
                let Pages {
                    blocks: ref mut value_blocks,
                    written: ref mut value_written,
                    scales: ref mut value_scales,
                    ..
                } = *vp;
                let (ks_arg, vs_arg) = if unit_fp8 {
                    (Arg::Write(key_scales), Arg::Write(value_scales))
                } else {
                    (Arg::from(0), Arg::from(0))
                };
                launch_args.extend([
                    Arg::Write(key_blocks),
                    Arg::Write(value_blocks),
                    Arg::Write(key_written),
                    Arg::Write(value_written),
                    ks_arg,
                    vs_arg,
                    Arg::Read(key_slots),
                ]);
            }
            for _ in chunk_len..MAX_CHUNK {
                launch_args.extend([
                    Arg::from(0),
                    Arg::from(0),
                    Arg::from(0),
                    Arg::from(0),
                    Arg::from(0),
                    Arg::from(0),
                    Arg::from(0),
                ]);
            }
            launch_args.extend([
                Arg::from(kv_stride),
                Arg::from(cache_strides[0]),
                Arg::from(cache_strides[1]),
                Arg::from(cache_strides[2]),
                Arg::from(num_pages),
                Arg::from(word(NAME, "tokens", tokens)?),
                Arg::from(word(NAME, "kv_heads", a.kv_heads)?),
                Arg::from(kvh_mul),
                Arg::from(kvh_shift),
                Arg::from(word(NAME, "pairs", pairs)?),
                Arg::from(word(NAME, "page", page)?),
                Arg::from(page_mul),
                Arg::from(page_shift),
                Arg::from(rope_mode),
                Arg::from(usize::from(a.centred)),
                Arg::from(a.eps),
            ]);
            compute::launch(&module, grid, &mut launch_args)?;
            chunk_start += chunk_len;
        }
        Ok(())
    }
}

/// Fuses verification output un-staging with sigmoid head gating (`attended * sigmoid(gate)`).
struct BuiltinGatedScatter {
    tactic: AttentionTactic,
}

impl Kernel<GatedScatter> for BuiltinGatedScatter {
    fn launch(&self, a: GatedScatterArgs<'_>) -> Result<()> {
        const NAME: &str = "gated_scatter";

        let (tokens, q_heads, head_dim) = heads_of(NAME, "attended", a.attended)?;
        let width = q_heads * head_dim;
        let out_dtype = a.attended.dtype();
        if a.gate.shape() != [tokens, width] || a.gate.strides().last() != Some(&1) {
            return Err(Error::new(format!(
                "{NAME}: gate {:?} strides {:?}, [{tokens}, {width}] unit-last expected",
                a.gate.shape(),
                a.gate.strides()
            )));
        }
        if a.out.is_bound() && (a.out.shape() != [tokens, width] || a.out.dtype() != out_dtype) {
            return Err(Error::new(format!(
                "{NAME}: out is {:?} of {:?}, [{tokens}, {width}] {out_dtype:?} expected",
                a.out.shape(),
                a.out.dtype()
            )));
        }
        if tokens == 0 {
            if !a.out.is_bound() {
                *a.out = Tensor::temporary(&[0, width], out_dtype);
            }
            return Ok(());
        }

        let keys = context::pages(a.present, a.layer, KEYS)?;
        let effective_span = if a.span == DEFAULT_SPAN {
            keys.span
        } else {
            a.span
        };
        let queries_col = stated(a.queries, &keys.queries);
        let (capability, _) = compute::properties()?.capability;
        let stage_span = if effective_span > 1
            && self.tactic == AttentionTactic::Trtllm
            && trtllm_matches(
                capability,
                (out_dtype, keys.blocks.dtype(), out_dtype),
                head_dim,
                keys.page,
                Phase::Decode,
            ) {
            effective_span
        } else {
            0
        };

        let attended_contig =
            a.attended.strides() == contiguous_strides(&[tokens, q_heads, head_dim]);
        if capability >= 9
            && out_dtype == DType::Bf16
            && a.gate.dtype() == DType::Bf16
            && attended_contig
        {
            let mut allocated =
                (!a.out.is_bound()).then(|| Tensor::temporary(&[tokens, width], DType::Bf16));
            let out = allocated.as_mut().unwrap_or(&mut *a.out);
            let (kernel_name, grid) = if tokens >= 128 && width >= 1024 {
                (
                    "hlse_gated_scatter_w4_bf16",
                    Grid::new([tokens, width.div_ceil(1024), 1]),
                )
            } else {
                (
                    "hlse_gated_scatter_bf16",
                    Grid::new([tokens, width.div_ceil(256), 1]),
                )
            };
            let module = compute::module(FUSED_ATTENTION, &[("KERNEL", Value::Text(kernel_name))])?;
            let gate_stride = a.gate.strides()[0];
            let (span_mul, span_shift) = fast_div_u31(stage_span);
            compute::launch(
                &module,
                grid,
                &mut [
                    Arg::Read(a.attended),
                    Arg::Read(a.gate),
                    Arg::Read(queries_col),
                    Arg::Write(out),
                    Arg::from(gate_stride),
                    Arg::from(word(NAME, "width", width)?),
                    Arg::from(word(NAME, "span", stage_span)?),
                    Arg::from(span_mul),
                    Arg::from(span_shift),
                ],
            )?;
            if let Some(tmp) = allocated {
                *a.out = tmp;
            }
            return Ok(());
        }

        // Exact fallback for non-BF16 or strided inputs.
        let unstaged;
        let flat = if stage_span > 1 {
            let mut tmp = Tensor::temporary(&[tokens, q_heads, head_dim], out_dtype);
            stage(
                a.attended,
                &mut tmp,
                queries_col,
                (stage_span, width),
                false,
            )?;
            unstaged = tmp;
            unstaged.reshape(&[tokens, width])?
        } else {
            a.attended.reshape(&[tokens, width])?
        };
        let mut gated_tmp = Tensor::unbound();
        crate::core::BuiltinActAndMul.launch(ActAndMulArgs {
            gate: a.gate,
            value: &flat,
            activation: activation::SIGMOID,
            stepwise: 0,
            out: &mut gated_tmp,
        })?;
        if a.out.is_bound() {
            copy(&gated_tmp, a.out)
        } else {
            *a.out = gated_tmp;
            Ok(())
        }
    }
}

/// The scores of the index keys each token may select among: `[tokens, max_pages · groups]`
/// FP32, entry `g` of a row the score of its request's group `g`, `Σ_h relu(q[t, h] · key[g])`,
/// and `−inf` from the token's visible count on. The products are MMAs of the queries' and keys'
/// type accumulated in FP32 (FP32 operands multiply in FP32), as vLLM's prompt logits kernel for
/// this indexer computes them; a tile of consecutive tokens of one request shares each load of
/// its keys.
///
/// Group `g` of a request is row `g mod groups` of block `tables[entry[t], g / groups]` of the
/// layer's [`INDEX_KEYS`], `[blocks, groups, width]`: a view of the device arena whose blocks lie
/// at its stride and whose groups of a block are contiguous.
struct BuiltinIndexScores;

impl Kernel<IndexScores> for BuiltinIndexScores {
    fn launch(&self, a: IndexScoresArgs<'_>) -> Result<()> {
        const NAME: &str = "index_scores";

        let keys = context::pages(a.present, a.layer, INDEX_KEYS)?;
        let [tokens, heads, width] = a.query.shape()[..] else {
            return Err(Error::new(format!(
                "{NAME}: the index queries are {:?}, [tokens, heads, width] expected",
                a.query.shape()
            )));
        };
        let [_, groups, key_width] = keys.blocks.shape()[..] else {
            return Err(Error::new(format!(
                "{NAME}: the index keys are {:?}, [blocks, groups, width] expected",
                keys.blocks.shape()
            )));
        };
        if key_width != width || heads == 0 || width == 0 || groups == 0 {
            return Err(Error::new(format!(
                "{NAME}: {heads} index heads of {width} elements against keys of {key_width} in \
                 blocks of {groups}"
            )));
        }
        contiguous(NAME, "index queries", a.query, a.query.dtype())?;
        let stride = block_stride(NAME, "index keys", &keys.blocks)?;
        let max_pages = indexed_table(NAME, &keys, a.entry, tokens)?;
        column(NAME, "visible counts", a.visible, tokens)?;

        let columns = max_pages * groups;
        let mut out = Tensor::temporary(&[tokens, columns], DType::F32);
        if tokens == 0 {
            *a.out = out;
            return Ok(());
        }
        let width_pad = padded(width);
        // A program's tokens: their heads fill the rows of one product's tile.
        let heads_pad = heads.next_power_of_two();
        let tile = (INDEX_SCORE_ROWS / heads_pad).max(1);
        let ieee = a.query.dtype() == DType::F32 || keys.blocks.dtype() == DType::F32;
        let module = compute::module(
            INDEX_SCORES,
            &[
                ("query", ptr_unaligned(a.query.dtype())),
                ("keys", ptr_unaligned(keys.blocks.dtype())),
                ("page_table", I32_PTR_UNALIGNED),
                ("rows", I32_PTR_UNALIGNED),
                ("visible", I32_PTR_UNALIGNED),
                ("out", F32_PTR_UNALIGNED),
                ("tokens", I32_ARG),
                ("max_pages", I32_ARG),
                ("page_stride", I64_ARG),
                ("HEADS", Value::from(heads)),
                ("HEADS_PAD", Value::from(heads_pad)),
                ("WIDTH", Value::from(width)),
                ("WIDTH_PAD", Value::from(width_pad)),
                ("GROUPS", Value::from(groups)),
                ("TOKENS", Value::from(tile)),
                ("BLOCK", Value::from(INDEX_SCORE_COLUMNS)),
                ("IEEE", Value::Bool(ieee)),
                ("num_warps", Value::Integer(INDEXED_WARPS)),
            ],
        )?;
        compute::launch(
            &module,
            Grid::new([
                columns.div_ceil(INDEX_SCORE_COLUMNS),
                tokens.div_ceil(tile),
                1,
            ]),
            &mut [
                Arg::Read(a.query),
                Arg::Read(&keys.blocks),
                Arg::Read(&keys.tables),
                Arg::Read(a.entry),
                Arg::Read(a.visible),
                Arg::Write(&mut out),
                Arg::from(tokens),
                Arg::from(max_pages),
                Arg::from(stride),
            ],
        )?;
        *a.out = out;
        Ok(())
    }
}

/// The attention of each query token over the positions its selection names, read from the
/// layer's [`KEYS`] and [`VALUES`]: `[tokens, heads, head_dim]` in the queries' type.
///
/// Position `n` of a token's request is row `n mod page` of block `tables[entry[t], n / page]`;
/// a negative entry of the selection names none, and a token that names none receives zeros.
///
/// Over a BF16, FP16 or FP32 cache ([`INDEXED_ATTENTION`]) one program takes one query head of a
/// token: the scores (times `scale`), the softmax and the sum are FP32; each normalized
/// probability is rounded into the cache's element type before it multiplies its value, so the
/// program visits the selection twice, once for the maximum and normaliser and once for the sum;
/// the output rounds once.
///
/// Over an E4M3 cache ([`INDEXED_ATTENTION_SCALED`]), which reads each row as its codes times its
/// block's scale (the lent `scales`, as the write keeps them), one program takes a token's query
/// heads of one key/value head, which read the same rows, and visits the selection in its order
/// in tiles of [`INDEXED_TILE`] entries with an online softmax: the scores are MMAs of the
/// queries' type (the codes converted exactly into it; FP32 queries multiply in FP32) accumulated
/// in FP32, times `scale` and the key scale; the running maximum and normaliser are FP32; each
/// tile's FP32 probabilities, times their blocks' value scales, multiply the codes in FP32; the
/// output rounds once. The scores' operand and accumulation types are those of vLLM's sparse GQA
/// kernel for Qwen's sparse attention; its weighted sum rounds the probabilities to FP16, which
/// this one does not. No probability is rounded here: an E4M3 cache's values are its codes times
/// a scale, a type no probability is rounded into.
struct BuiltinIndexedAttention;

impl Kernel<IndexedAttention> for BuiltinIndexedAttention {
    fn launch(&self, a: IndexedAttentionArgs<'_>) -> Result<()> {
        const NAME: &str = "indexed_attention";

        let keys = context::pages(a.present, a.layer, KEYS)?;
        let values = context::pages(a.present, a.layer, VALUES)?;
        let [tokens, heads, head_dim] = a.query.shape()[..] else {
            return Err(Error::new(format!(
                "{NAME}: the queries are {:?}, [tokens, heads, head_dim] expected",
                a.query.shape()
            )));
        };
        contiguous(NAME, "queries", a.query, a.query.dtype())?;
        let (page, kv_heads, key_dim) = plane_of(NAME, "keys", &keys)?;
        let cache = keys.blocks.dtype();
        if plane_of(NAME, "values", &values)? != (page, kv_heads, key_dim)
            || values.blocks.dtype() != cache
            || key_dim != head_dim
            || !heads.is_multiple_of(kv_heads)
            || !matches!(cache, DType::Bf16 | DType::F16 | DType::F32 | DType::Fp8)
        {
            return Err(Error::new(format!(
                "{NAME}: {heads} query heads of {head_dim} over {cache:?} keys of {:?} and \
                 {:?} values of {:?}: a BF16, F16, F32 or E4M3 cache the query heads group",
                keys.blocks.shape(),
                values.blocks.dtype(),
                values.blocks.shape()
            )));
        }
        let stride = block_stride(NAME, "keys", &keys.blocks)?;
        if block_stride(NAME, "values", &values.blocks)? != stride {
            return Err(Error::new(format!(
                "{NAME}: keys at strides {:?} and values at {:?}: one block stride expected",
                keys.blocks.strides(),
                values.blocks.strides()
            )));
        }
        // An E4M3 cache's block scales: such a cache is attended by its own program, a dense
        // cache by the program that rounds the probabilities into its type.
        let scaled = scale_of(NAME, "keys", &keys)?.is_some();
        if scale_of(NAME, "values", &values)?.is_some() != scaled {
            return Err(Error::new(format!(
                "{NAME}: keys and values of one cache, scaled alike"
            )));
        }
        let max_pages = indexed_table(NAME, &keys, a.entry, tokens)?;
        let [selected, columns] = a.selection.shape()[..] else {
            return Err(Error::new(format!(
                "{NAME}: the selection is {:?}, [tokens, columns] expected",
                a.selection.shape()
            )));
        };
        if selected != tokens || columns == 0 {
            return Err(Error::new(format!(
                "{NAME}: a selection of {:?} for {tokens} tokens",
                a.selection.shape()
            )));
        }
        contiguous(NAME, "selection", a.selection, DType::I32)?;

        let dtype = a.query.dtype();
        let mut out = Tensor::temporary(&[tokens, heads, head_dim], dtype);
        if tokens == 0 {
            *a.out = out;
            return Ok(());
        }
        let dim_pad = padded(head_dim);
        if !scaled {
            let module = compute::module(
                INDEXED_ATTENTION,
                &[
                    ("query", ptr_unaligned(dtype)),
                    ("key", ptr_unaligned(cache)),
                    ("value", ptr_unaligned(cache)),
                    ("page_table", I32_PTR_UNALIGNED),
                    ("rows", I32_PTR_UNALIGNED),
                    ("selection", I32_PTR_UNALIGNED),
                    ("out", ptr_unaligned(dtype)),
                    ("max_pages", I32_ARG),
                    ("columns", I32_ARG),
                    ("page_stride", I64_ARG),
                    ("scale", F32_ARG),
                    ("HEADS", Value::from(heads)),
                    ("KV_HEADS", Value::from(kv_heads)),
                    ("HEAD_DIM", Value::from(head_dim)),
                    ("DIM_PAD", Value::from(dim_pad)),
                    ("PAGE", Value::from(page)),
                    ("BLOCK_N", Value::from(indexed_rows(dim_pad, 64))),
                    ("num_warps", Value::Integer(INDEXED_WARPS)),
                ],
            )?;
            compute::launch(
                &module,
                Grid::new([heads, tokens, 1]),
                &mut [
                    Arg::Read(a.query),
                    Arg::Read(&keys.blocks),
                    Arg::Read(&values.blocks),
                    Arg::Read(&keys.tables),
                    Arg::Read(a.entry),
                    Arg::Read(a.selection),
                    Arg::Write(&mut out),
                    Arg::from(max_pages),
                    Arg::from(columns),
                    Arg::from(stride),
                    Arg::from(a.scale),
                ],
            )?;
            *a.out = out;
            return Ok(());
        }

        // A key/value head's query heads, padded to a power of two of at least eight rows.
        let group_pad = (heads / kv_heads).next_power_of_two().max(8);
        let module = compute::module(
            INDEXED_ATTENTION_SCALED,
            &[
                ("query", ptr_unaligned(dtype)),
                ("key", ptr_unaligned(cache)),
                ("value", ptr_unaligned(cache)),
                ("key_scales", F32_PTR_UNALIGNED),
                ("value_scales", F32_PTR_UNALIGNED),
                ("page_table", I32_PTR_UNALIGNED),
                ("rows", I32_PTR_UNALIGNED),
                ("selection", I32_PTR_UNALIGNED),
                ("out", ptr_unaligned(dtype)),
                ("max_pages", I32_ARG),
                ("columns", I32_ARG),
                ("page_stride", I64_ARG),
                ("scale", F32_ARG),
                ("HEADS", Value::from(heads)),
                ("KV_HEADS", Value::from(kv_heads)),
                ("HEAD_DIM", Value::from(head_dim)),
                ("DIM_PAD", Value::from(dim_pad)),
                ("BLOCK_M", Value::from(group_pad)),
                ("PAGE", Value::from(page)),
                ("BLOCK_N", Value::from(INDEXED_TILE)),
                ("STAGES", Value::Integer(INDEXED_STAGES)),
                ("num_warps", Value::Integer(INDEXED_ATTENTION_WARPS)),
            ],
        )?;
        compute::launch(
            &module,
            Grid::new([kv_heads, tokens, 1]),
            &mut [
                Arg::Read(a.query),
                Arg::Read(&keys.blocks),
                Arg::Read(&values.blocks),
                Arg::Read(&keys.scales),
                Arg::Read(&values.scales),
                Arg::Read(&keys.tables),
                Arg::Read(a.entry),
                Arg::Read(a.selection),
                Arg::Write(&mut out),
                Arg::from(max_pages),
                Arg::from(columns),
                Arg::from(stride),
                Arg::from(a.scale),
            ],
        )?;
        *a.out = out;
        Ok(())
    }
}

pub(crate) fn register() {
    register_paged_attention(AttentionTactic::default());
    register::kernel::<IndexScores>("", BuiltinIndexScores);
    register::kernel::<IndexedAttention>("", BuiltinIndexedAttention);
}

/// Registers the built-in `kv_write`, `paged_attention`, `staged_attention`, `rope_kv_stage`,
/// `rope_kv_write` and `gated_scatter` computing with the programs `tactic` selects, for every
/// call of the operators. A deployment's `main` calls it to choose the tactic: its module's
/// registration covers the built-in one.
pub fn register_paged_attention(tactic: AttentionTactic) {
    register::kernel::<KvWrite>("", BuiltinKvWrite { tactic });
    register::kernel::<PagedAttention>("", BuiltinPagedAttention { tactic });
    register::kernel::<StagedAttention>("", BuiltinStagedAttention { tactic });
    register::kernel::<RopeKvStage>("", BuiltinRopeKvStage { tactic });
    register::kernel::<RopeKvWrite>("", BuiltinRopeKvWrite { tactic });
    register::kernel::<GatedScatter>("", BuiltinGatedScatter { tactic });
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use std::cell::RefCell;
    use std::collections::BTreeMap;
    use std::rc::Rc;

    use hlse::abi::{self, Argument};
    use hlse::base::test_objects::{self, Dispatcher};
    use hlse::compute::Properties;
    use hlse::interface::{Interface, output};
    use hlse::objects::{Device, Module, Tensor as TensorApi};
    use hlse::tensor::{DType, Tensor};

    use super::*;

    struct MockScatter {
        next_handle: u32,
        tensors: BTreeMap<u32, (Vec<u64>, Vec<u64>, DType)>,
        pages_handles: Vec<u32>,
        pages_numbers: Vec<u64>,
        launches: Rc<RefCell<Vec<Vec<Argument>>>>,
    }

    impl MockScatter {
        fn new(
            cache_dtype: DType,
            page: usize,
            span: usize,
        ) -> (Self, Rc<RefCell<Vec<Vec<Argument>>>>) {
            let launches = Rc::new(RefCell::new(Vec::new()));
            let mut mock = Self {
                next_handle: 10,
                tensors: BTreeMap::new(),
                pages_handles: Vec::new(),
                pages_numbers: vec![page as u64, span as u64],
                launches: Rc::clone(&launches),
            };
            let blocks = mock.insert_raw(&[4, page, 2, 128], cache_dtype);
            let scales = mock.insert_raw(&[4], DType::F32);
            let written = mock.insert_raw(&[4], DType::U8);
            let tables = mock.insert_raw(&[2, 2], DType::U32);
            let writable = mock.insert_raw(&[2, 2], DType::U32);
            let lengths = mock.insert_raw(&[2], DType::U32);
            let offsets = mock.insert_raw(&[3], DType::U32);
            let queries = mock.insert_raw(&[2], DType::U32);
            let slots = mock.insert_raw(&[8], DType::I64);
            let workspace = mock.insert_raw(&[1024], DType::U8);
            let entries = 0;
            mock.pages_handles = vec![
                blocks, scales, written, tables, writable, lengths, offsets, queries, slots,
                workspace, entries,
            ];
            (mock, launches)
        }

        fn insert_raw(&mut self, shape: &[usize], dtype: DType) -> u32 {
            let id = self.next_handle;
            self.next_handle += 1;
            let strides: Vec<u64> = contiguous_strides(shape)
                .into_iter()
                .map(|s| s as u64)
                .collect();
            let shape_u64: Vec<u64> = shape.iter().map(|&d| d as u64).collect();
            self.tensors.insert(id, (shape_u64, strides, dtype));
            id
        }

        fn insert(&mut self, shape: &[usize], dtype: DType) -> Tensor {
            Tensor::from_handle_raw(self.insert_raw(shape, dtype))
        }
    }

    impl Dispatcher for MockScatter {
        fn call(
            &mut self,
            handle: u32,
            interface: &str,
            method: u32,
            input: &[u8],
        ) -> Result<Vec<u8>> {
            let idx = method as usize;
            match interface {
                "Tensor" => match <dyn TensorApi as Interface>::METHODS.get(idx).copied() {
                    Some("shape") => output(&self.tensors[&handle].0),
                    Some("strides") => output(&self.tensors[&handle].1),
                    Some("dtype") => output(&abi::dtype_code(self.tensors[&handle].2)),
                    Some("context_pages") => {
                        output(&(self.pages_handles.clone(), self.pages_numbers.clone()))
                    }
                    Some("reshape") => {
                        let new_shape: Vec<u64> = abi::decode(input)?;
                        let dtype = self.tensors[&handle].2;
                        let usize_shape: Vec<usize> =
                            new_shape.iter().map(|&d| d as usize).collect();
                        let id = self.insert_raw(&usize_shape, dtype);
                        output(&id)
                    }
                    Some("release") => output(&()),
                    other => Err(Error::new(format!("unexpected Tensor method {other:?}"))),
                },
                "Device" => match <dyn Device as Interface>::METHODS.get(idx).copied() {
                    Some("properties") => output(&Properties {
                        capability: (10, 0),
                        multiprocessors: 148,
                    }),
                    Some("tensor_temporary") => {
                        let (shape, dtype_code): (Vec<u64>, u32) = abi::decode(input)?;
                        let dtype = abi::dtype_of(dtype_code)
                            .ok_or_else(|| Error::new("invalid dtype code"))?;
                        let usize_shape: Vec<usize> = shape.iter().map(|&d| d as usize).collect();
                        let id = self.insert_raw(&usize_shape, dtype);
                        output(&id)
                    }
                    Some("compile_module") => output(&100_u32),
                    other => Err(Error::new(format!("unexpected Device method {other:?}"))),
                },
                "Module" => match <dyn Module as Interface>::METHODS.get(idx).copied() {
                    Some("launch") => {
                        let (_grid, args): ([u64; 3], Vec<Argument>) = abi::decode(input)?;
                        self.launches.borrow_mut().push(args);
                        output(&())
                    }
                    other => Err(Error::new(format!("unexpected Module method {other:?}"))),
                },
                other => Err(Error::new(format!("unexpected interface {other}"))),
            }
        }

        fn startup(&mut self, interface: &str) -> Result<u32> {
            match interface {
                "Device" => Ok(1),
                other => Err(Error::new(format!("unexpected startup {other}"))),
            }
        }
    }

    #[test]
    fn gated_scatter_respects_attention_tactic_for_staging() {
        for (tactic, expected_span) in [
            (AttentionTactic::Triton, 0_i128),
            (AttentionTactic::Trtllm, 4_i128),
        ] {
            let (mut mock, launches) = MockScatter::new(DType::Bf16, 64, 4);
            let attended = mock.insert(&[8, 4, 128], DType::Bf16);
            let gate = mock.insert(&[8, 512], DType::Bf16);
            let past = mock.insert(&[1], DType::U8);
            let mut present = mock.insert(&[1], DType::U8);
            let unbound = Tensor::unbound();
            let mut out = Tensor::unbound();
            test_objects::scope(Box::new(mock), || {
                BuiltinGatedScatter { tactic }
                    .launch(GatedScatterArgs {
                        attended: &attended,
                        gate: &gate,
                        past: &past,
                        present: &mut present,
                        layer: 0,
                        queries: &unbound,
                        span: DEFAULT_SPAN,
                        out: &mut out,
                    })
                    .expect("gated_scatter launch succeeds");
                assert!(out.is_bound());
                assert_eq!(out.shape(), vec![8, 512]);
            });
            let launches = launches.borrow();
            assert_eq!(launches.len(), 1);
            // Argument index 6 is `stage_span`.
            assert_eq!(launches[0][6], Argument::Integer(expected_span));
        }
    }

    #[test]
    fn gated_scatter_fallback_binds_unbound_out_and_validates_bound_out() {
        let (mut mock, _) = MockScatter::new(DType::F32, 64, 4);
        let attended = mock.insert(&[8, 4, 128], DType::F32);
        let gate = mock.insert(&[8, 512], DType::F32);
        let past = mock.insert(&[1], DType::U8);
        let mut present = mock.insert(&[1], DType::U8);
        let bad_out = mock.insert(&[8, 256], DType::F32);
        let unbound = Tensor::unbound();
        let mut out = Tensor::unbound();
        test_objects::scope(Box::new(mock), || {
            BuiltinGatedScatter {
                tactic: AttentionTactic::Triton,
            }
            .launch(GatedScatterArgs {
                attended: &attended,
                gate: &gate,
                past: &past,
                present: &mut present,
                layer: 0,
                queries: &unbound,
                span: DEFAULT_SPAN,
                out: &mut out,
            })
            .expect("fallback binds unbound out");
            assert!(out.is_bound());
            assert_eq!(out.shape(), vec![8, 512]);

            let mut mismatched = bad_out;
            let err = BuiltinGatedScatter {
                tactic: AttentionTactic::Triton,
            }
            .launch(GatedScatterArgs {
                attended: &attended,
                gate: &gate,
                past: &past,
                present: &mut present,
                layer: 0,
                queries: &unbound,
                span: DEFAULT_SPAN,
                out: &mut mismatched,
            })
            .unwrap_err();
            assert!(err.to_string().contains("out is"));
        });
    }
}

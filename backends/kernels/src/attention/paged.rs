//! `paged_attention`'s kernels: trtllm-gen's FMHA kernels for a cache of the queries' own 16-bit
//! type, and this package's Triton programs for every other cache.
//!
//! trtllm-gen's library holds dense kernels only for a cache of the queries' own type
//! (`QkvBfloat16OBfloat16`, `QkvFp16OFp16`) at the head widths 64, 128 and 256 and the pages of
//! 16, 32 and 64 tokens, so its kernel registers at exactly those keys (`<phase>/<dtype>/<dtype>/
//! <head_dim>/<page>`, [`ops::attention::PagedAttention::key`]). It reads no per-page scale: its
//! E4M3 kernels read one block scale per sixteen head elements, which the call does not carry.
//! The Triton programs, registered at the operator's name, serve the rest: an E4M3 page with one
//! FP32 scale per page and a dense page (BF16, F16 or F32) of another type than the queries,
//! widened to FP32 as they are read.
//!
//! The trtllm-gen kernel's workspace is the call's `workspace`, a transient region the worker
//! zeroes before its first use: the decode keeps its multi-CTA reduction counters at its head
//! (`ops::attention::arrival_counter_bytes`), and the split-key scratch follows them.

use std::ffi::{c_char, c_void};

use ops::attention::{self, Args, PagedAttention};
use ops::compute::{self, Arg, File, Source, Value};
use ops::{Error, Kernel, LaunchGrid, Operand, Registry, Result, abi};
use tensor::DType;

use super::{check_vector_alignment, head_stride, pointer, pointer_mut, row_stride, to_i64};
use crate::triton::pointer as typed;

const NAME: &str = "paged_attention";

/// The Triton programs' source: a decode program and a prefill program of one module.
const PROGRAMS: [File; 1] = [File {
    path: "paged_attention.py",
    text: include_str!("paged_attention.py"),
}];

/// The decode program: one program per (query row, query head) traverses the row's pages with a
/// running maximum, normaliser and accumulator.
const DECODE: Source = Source::Triton {
    files: &PROGRAMS,
    module: "paged_attention",
    kernel: "_paged_attention_decode_kernel",
};

/// The prefill program: one program per tile of a batch row's query tokens and one key-value
/// head, causally masked.
const PREFILL: Source = Source::Triton {
    files: &PROGRAMS,
    module: "paged_attention",
    kernel: "_paged_attention_prefill_kernel",
};

/// trtllm-gen's FMHA launch code with this package's entry, compiled against the pinned
/// library's generated kernel table, with the cubins a compilation can select published beside
/// the module (`trtllm/build.py`).
const TRTLLM: Source = Source::Cuda {
    files: &[
        File {
            path: "build.py",
            text: include_str!("trtllm/build.py"),
        },
        File {
            path: "entry.cu",
            text: include_str!("trtllm/entry.cu"),
        },
    ],
    module: "build",
};

/// The element types trtllm-gen's library holds dense kernels for, a cache of the queries' own.
const TRTLLM_TYPES: [DType; 2] = [DType::BF16, DType::F16];

/// The head widths the library's kernels are compiled for.
const TRTLLM_HEADS: [u64; 3] = [64, 128, 256];

/// The pages the library's paged kernels read.
const TRTLLM_PAGES: [u64; 3] = [16, 32, 64];

pub(super) fn register(registry: &mut Registry) {
    registry.kernel::<PagedAttention, _>(crate::PACKAGE, "", PagedTriton);

    for phase in [attention::Phase::Prefill, attention::Phase::Decode] {
        for dtype in TRTLLM_TYPES {
            for head_dim in TRTLLM_HEADS {
                for page in TRTLLM_PAGES {
                    let name = abi::name(dtype);
                    let path = format!("{phase}/{name}/{name}/{head_dim}/{page}");
                    registry.kernel::<PagedAttention, _>(crate::PACKAGE, &path, PagedTrtllm);
                }
            }
        }
    }
}

/// What every paged call states and every kernel holds it to: its extents, as the operands give
/// them.
struct Extents {
    tokens: u64,
    q_heads: u64,
    kv_heads: u64,
    head_dim: u64,
    page_size: u64,
    batch: u64,
    max_pages: u64,
}

/// Checks the operator's own conditions on a call, which every kernel's program relies on, and
/// returns its extents.
///
/// `page_table`'s entries are indices below `pages`, and nothing here checks that: a kernel
/// dereferences every entry it reads with no bound, so the invariant belongs to the table's
/// producer, and a check here would have to read device memory.
fn check(args: &Args) -> Result<Extents> {
    // The token count is the first extent of a `[tokens, heads, head_dim]` query; `rows()` is the
    // product of every extent but the last and would count tokens times heads.
    args.query.require_rank(NAME, 3)?;
    let (tokens, q_heads, head_dim) = (args.query.dim(0), args.query.dim(1), args.query.dim(2));
    args.query.require_row(NAME, args.query.dtype, head_dim)?;
    if args.query.stride(1) != head_dim {
        return Err(Error::argument(
            NAME,
            format!(
                "expected {head_dim} elements between query heads, found {}",
                args.query.stride(1)
            ),
        ));
    }
    args.out.require_shape(NAME, &[tokens, q_heads, head_dim])?;
    args.out.require_row(NAME, args.out.dtype, head_dim)?;

    args.key.require_rank(NAME, 4)?;
    let (page_size, kv_heads) = (args.key.dim(1), args.key.dim(2));
    for cache in [&args.key, &args.value] {
        if cache.dtype != args.key.dtype {
            return Err(Error::argument(
                NAME,
                format!(
                    "expected {} cached keys and values, found {}",
                    abi::name(args.key.dtype),
                    abi::name(cache.dtype)
                ),
            ));
        }
        cache.require_shape(NAME, &[args.key.dim(0), page_size, kv_heads, head_dim])?;
        if cache.last_stride() != 1 {
            return Err(Error::argument(
                NAME,
                format!(
                    "expected a unit stride on the cache's last axis, found {}",
                    cache.last_stride()
                ),
            ));
        }
    }
    if kv_heads == 0 || !q_heads.is_multiple_of(kv_heads) {
        return Err(Error::argument(
            NAME,
            format!("{q_heads} query heads do not divide into {kv_heads} key-value heads"),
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

    args.page_table.require_rank(NAME, 2)?;
    if args.page_table.dtype != DType::U32 || args.page_table.last_stride() != 1 {
        return Err(Error::argument(
            NAME,
            format!(
                "expected u32 pages with a unit stride on the last axis, found {}",
                abi::name(args.page_table.dtype)
            ),
        ));
    }
    let (batch, max_pages) = (args.page_table.dim(0), args.page_table.dim(1));
    args.seq_lens.require_shape(NAME, &[batch])?;
    if args.seq_lens.dtype != DType::U32 {
        return Err(Error::argument(
            NAME,
            format!(
                "expected u32 lengths, found {}",
                abi::name(args.seq_lens.dtype)
            ),
        ));
    }
    for (name, view) in [
        ("page_table", &args.page_table),
        ("seq_lens", &args.seq_lens),
    ] {
        if !view.ptr.address().is_multiple_of(16) {
            return Err(Error::argument(
                NAME,
                format!(
                    "the programs read {name} in 16-byte units; its first address {:#x} is not a \
                     multiple of 16",
                    view.ptr.address()
                ),
            ));
        }
    }

    match args.phase {
        attention::Phase::Prefill => {
            if args.cum_seq_lens_q.rank() != 1 || args.cum_seq_lens_q.dtype != DType::U32 {
                return Err(Error::argument(
                    NAME,
                    "a prefill passes its packed query offsets as a u32 [batch + 1] view",
                ));
            }
            if batch > 0 && args.cum_seq_lens_q.numel() != batch + 1 {
                return Err(Error::argument(
                    NAME,
                    format!(
                        "expected {} query offsets, found {}",
                        batch + 1,
                        args.cum_seq_lens_q.numel()
                    ),
                ));
            }
        }
        attention::Phase::Decode => {
            // A decode (or speculative verification) has a uniform query count `q_len = tokens /
            // batch` per page-table row, laid out contiguously as `[batch, q_len, q_heads, dim]`.
            if batch == 0 || !tokens.is_multiple_of(batch) {
                return Err(Error::argument(
                    NAME,
                    format!(
                        "a decode has a uniform query count per page-table row: {batch} rows of \
                         pages, {tokens} rows of queries"
                    ),
                ));
            }
        }
    }

    // A quantized cache holds each page divided by its own scale; any other holds none.
    let quantized = matches!(args.key.dtype, DType::F8E4M3 | DType::F4);
    match (quantized, &args.key_scale, &args.value_scale) {
        (false, None, None) => {}
        (true, Some(key), Some(value)) => {
            for (name, view) in [("key_scale", key), ("value_scale", value)] {
                view.require_shape(NAME, &[args.key.dim(0), 1, 1, 1])?;
                if view.dtype != DType::F32 {
                    return Err(Error::argument(
                        NAME,
                        format!("expected an f32 {name}, found {}", abi::name(view.dtype)),
                    ));
                }
            }
        }
        (true, _, _) => {
            return Err(Error::argument(
                NAME,
                format!(
                    "a {} cache is read through one scale per page, and the call passes fewer",
                    abi::name(args.key.dtype)
                ),
            ));
        }
        (false, _, _) => {
            return Err(Error::argument(
                NAME,
                "the call passes page scales for an unquantized cache",
            ));
        }
    }

    if args.workspace.dtype != DType::U8 || args.workspace.numel() == 0 {
        return Err(Error::argument(
            NAME,
            "the call passes its kernel's workspace as a non-empty u8 view",
        ));
    }

    Ok(Extents {
        tokens,
        q_heads,
        kv_heads,
        head_dim,
        page_size,
        batch,
        max_pages,
    })
}

/// The call structure trtllm-gen's entry receives, declared to it as
/// `uniserve_paged_attention_call` (`uniserve_paged_attention.h`, generated with its layout
/// asserted: `crate::headers`).
///
/// The entry caches what it derives from these fields per (device, element types) — the SM count,
/// the loaded cubins, the runner — so nothing here is a device property.
#[repr(C)]
#[derive(ops::abi::Layout)]
pub(crate) struct Call {
    /// `[tokens, q_heads, head_dim]`.
    pub out: *mut c_void,
    /// `[tokens, q_heads, head_dim]`.
    pub query: *const c_void,
    /// `[pages, page_size, kv_heads, head_dim]`.
    pub key: *const c_void,
    /// `[pages, page_size, kv_heads, head_dim]`.
    pub value: *const c_void,
    /// `[pages, 1, 1, 1]` f32 key scales; null for an unquantized cache.
    pub key_scale: *const c_void,
    /// `[pages, 1, 1, 1]` f32 value scales; null for an unquantized cache.
    pub value_scale: *const c_void,
    /// The kernel's transient workspace.
    pub workspace: *mut c_void,
    /// `[batch, max_pages]` i32.
    pub page_table: *const i32,
    /// `[batch]` i32.
    pub seq_lens: *const i32,
    /// `[batch + 1]` i32; null at decode.
    pub cum_seq_lens_q: *const i32,
    /// Rows of the page table.
    pub batch: i64,
    /// Query rows.
    pub tokens: i64,
    /// Longest row's query count in this call; 1 at decode.
    pub max_q_len: i64,
    /// Page table width times page size: the longest possible key count.
    pub max_kv_len: i64,
    /// Pages the pool holds.
    pub num_pages: i64,
    /// Tokens per page.
    pub page_size: i64,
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
    /// Elements between consecutive pages.
    pub kv_stride_page: i64,
    /// Elements between consecutive tokens inside a page.
    pub kv_stride_tokens: i64,
    /// Elements between consecutive key/value heads.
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
    /// Bytes of the workspace.
    pub workspace_bytes: i64,
    /// `DType`'s ABI number of the queries.
    pub dtype_query: i64,
    /// `DType`'s ABI number of the cached keys and values.
    pub dtype_key_value: i64,
    /// `DType`'s ABI number of the output.
    pub dtype_output: i64,
    /// The call's [`Phase`], by its number.
    pub phase: i64,
    /// The entry's message on a nonzero return.
    pub error: [c_char; abi::MESSAGE],
}

impl ops::NativeCall for Call {
    fn message(&self) -> Option<&str> {
        abi::message(&self.error)
    }
}

/// The phase of a call, as [`Call`] numbers it (`uniserve_phase` in
/// `uniserve_paged_attention.h`).
#[repr(i32)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Phase {
    /// Packed query rows with `cum_seq_lens_q` offsets.
    Prefill = 0,
    /// One query row per sequence, aligned to the end of its keys.
    Decode = 1,
}

impl From<attention::Phase> for Phase {
    fn from(phase: attention::Phase) -> Self {
        match phase {
            attention::Phase::Prefill => Self::Prefill,
            attention::Phase::Decode => Self::Decode,
        }
    }
}

/// `paged_attention` on trtllm-gen's FMHA kernels, for a cache of the queries' own 16-bit type.
///
/// On a target without tensor memory, which trtllm-gen's kernels are compiled for, the Triton
/// programs compute the call.
struct PagedTrtllm;

impl Kernel<PagedAttention> for PagedTrtllm {
    fn launch(&self, args: Args) -> Result<()> {
        if compute::target()?.is_some_and(|target| !target.facts().tensor_memory) {
            return PagedTriton.launch(args);
        }

        let extents = check(&args)?;
        let dtype = args.query.dtype;
        if args.key.dtype != dtype || args.out.dtype != dtype {
            return Err(Error::argument(
                NAME,
                format!(
                    "trtllm-gen's kernels read a cache of the queries' type and write it: {} \
                     queries, a {} cache and a {} output",
                    abi::name(dtype),
                    abi::name(args.key.dtype),
                    abi::name(args.out.dtype)
                ),
            ));
        }
        if args.window_left >= 0 {
            return Err(Error::argument(
                NAME,
                format!(
                    "the trtllm module is compiled without an attention window; the call asks for {}",
                    args.window_left
                ),
            ));
        }

        // The generation kernels a decode runs take the causal mask whatever the call's: one
        // query token per row sees the same keys under either.
        let causal = args.causal || args.phase == attention::Phase::Decode;
        let module = compute::module(
            &TRTLLM,
            &[
                ("phase", args.phase.to_string().into()),
                ("dtype", abi::name(dtype).into()),
                ("head_dim", extents.head_dim.into()),
                ("page", extents.page_size.into()),
                ("causal", causal.into()),
            ],
        )?;

        // A decode uses uniform `max_q_len = tokens / batch` with no `cum_seq_lens_q` offsets.
        let cum_seq_lens_q = if args.phase == attention::Phase::Decode {
            std::ptr::null()
        } else {
            pointer(&args.cum_seq_lens_q)
        };
        let max_q_len = match args.phase {
            // The longest row is known only from the offsets on the device; the packed token
            // count bounds every row.
            attention::Phase::Prefill => extents.tokens,
            attention::Phase::Decode => extents.tokens / extents.batch,
        };

        let mut call = Call {
            out: pointer_mut(&args.out),
            query: pointer(&args.query),
            key: pointer(&args.key),
            value: pointer(&args.value),
            key_scale: std::ptr::null(),
            value_scale: std::ptr::null(),
            workspace: pointer_mut(&args.workspace),
            page_table: pointer(&args.page_table),
            seq_lens: pointer(&args.seq_lens),
            cum_seq_lens_q,
            batch: to_i64(NAME, extents.batch)?,
            tokens: to_i64(NAME, extents.tokens)?,
            max_q_len: to_i64(NAME, max_q_len)?,
            max_kv_len: to_i64(NAME, extents.max_pages * extents.page_size)?,
            num_pages: to_i64(NAME, args.key.dim(0))?,
            page_size: to_i64(NAME, extents.page_size)?,
            q_heads: to_i64(NAME, extents.q_heads)?,
            kv_heads: to_i64(NAME, extents.kv_heads)?,
            head_dim: to_i64(NAME, extents.head_dim)?,
            q_stride_tokens: to_i64(NAME, row_stride(&args.query))?,
            q_stride_heads: to_i64(NAME, head_stride(&args.query))?,
            kv_stride_page: to_i64(NAME, args.key.stride(0))?,
            kv_stride_tokens: to_i64(NAME, args.key.stride(1))?,
            kv_stride_heads: to_i64(NAME, args.key.stride(2))?,
            o_stride_tokens: to_i64(NAME, row_stride(&args.out))?,
            o_stride_heads: to_i64(NAME, head_stride(&args.out))?,
            scale: f64::from(args.scale),
            window_left: i64::from(args.window_left),
            causal: i64::from(causal),
            workspace_bytes: to_i64(NAME, args.workspace.numel())?,
            dtype_query: abi::code(dtype)?,
            dtype_key_value: abi::code(args.key.dtype)?,
            dtype_output: abi::code(args.out.dtype)?,
            phase: Phase::from(args.phase) as i64,
            error: [0; abi::MESSAGE],
        };
        compute::launch(
            &module,
            LaunchGrid::linear(1)?,
            &mut [Arg::Native(&mut call)],
        )
    }
}

/// The most (query token, query head) pairs one prefill program holds, its `BLOCK_Q · GROUP_PAD`,
/// and the most elements its query tile holds, which lowers the pairs for a wide head (sixty-four
/// at a head of 256, thirty-two at 512) so that the tile, its accumulator and the key tile fit one
/// multiprocessor without spilling (`TILE_ROWS`, `TILE_ELEMENTS` of `paged_attention.py`).
const TILE_ROWS: u64 = 128;
const TILE_ELEMENTS: u64 = 16384;

/// The key tile's elements, `TILE · HEAD_DIM` (`KEY_TILE_ELEMENTS` of `paged_attention.py`).
const KEY_TILE_ELEMENTS: u64 = 8192;

/// The prefill program's warps and software-pipelining stages: eight warps over its query tile,
/// and the next key tile's loads in flight during this one's products (`PREFILL_OPTIONS`).
const PREFILL_WARPS: i64 = 8;
const PREFILL_STAGES: i64 = 2;

/// The decode program's stages: Triton's default on an NVIDIA target, the decode program stating
/// none of its own.
const DECODE_STAGES: i64 = 3;

/// The prefill program's tiles for `q_heads` query heads over `kv_heads` key-value heads of
/// `head_dim`: `(BLOCK_Q, GROUP_PAD, TILE)`, as `prefill_tiles` of `paged_attention.py` states
/// them. `GROUP_PAD` is the head group rounded up to a power of two, `BLOCK_Q` the query tokens
/// of one program, `TILE` the keys one iteration reads.
fn prefill_tiles(q_heads: u64, kv_heads: u64, head_dim: u64) -> (u64, u64, u64) {
    let group_pad = (q_heads / kv_heads).next_power_of_two();
    let rows = (TILE_ELEMENTS / head_dim).clamp(16, TILE_ROWS);
    (
        (rows / group_pad).max(1),
        group_pad,
        (KEY_TILE_ELEMENTS / head_dim).max(16),
    )
}

/// `paged_attention` on this package's Triton programs: any cache whose element the programs
/// widen to FP32 (E4M3 with one scale per page, BF16, F16, F32), causal and without a window.
///
/// **Two programs of one module.** Decode runs one program per (query row, query head) along
/// the row's page table; prefill runs one program per tile of a batch row's query tokens and one
/// key-value head, places each row's queries at the end of its keys, masks each at its own key,
/// and writes zero to the tokens past the last row's end.
struct PagedTriton;

impl Kernel<PagedAttention> for PagedTriton {
    fn launch(&self, args: Args) -> Result<()> {
        let extents = check(&args)?;

        // An E4M3 page's own scales; a dense page's programs never read them and are passed the
        // null address.
        let null = Operand::unread().ptr;
        let quantized = match args.key.dtype {
            DType::F8E4M3 => true,
            DType::BF16 | DType::F16 | DType::F32 => false,
            other => {
                return Err(Error::argument(
                    NAME,
                    format!(
                        "the Triton programs read an E4M3, BF16, F16 or F32 page, and the cache \
                         is {}",
                        abi::name(other)
                    ),
                ));
            }
        };
        let (key_scale, value_scale) = match (&args.key_scale, &args.value_scale) {
            (Some(key), Some(value)) => (key.ptr, value.ptr),
            _ => (null, null),
        };
        let out_bf16 = match args.out.dtype {
            DType::BF16 => true,
            DType::F16 => false,
            other => {
                return Err(Error::argument(
                    NAME,
                    format!(
                        "the Triton programs write BF16 or F16, and the output is {}",
                        abi::name(other)
                    ),
                ));
            }
        };
        if !matches!(args.query.dtype, DType::BF16 | DType::F16) {
            return Err(Error::argument(
                NAME,
                format!(
                    "the Triton programs read BF16 or F16 queries, not {}",
                    abi::name(args.query.dtype)
                ),
            ));
        }
        // `-1` is "no window", which every program here is compiled for.
        if args.window_left >= 0 {
            return Err(Error::argument(
                NAME,
                format!(
                    "the Triton programs are compiled without an attention window; the call asks \
                     for a {} token window",
                    args.window_left
                ),
            ));
        }
        if !args.causal {
            return Err(Error::argument(
                NAME,
                "the Triton programs compute the causal mask, and the call is dense",
            ));
        }
        for extent in [extents.head_dim, extents.page_size] {
            if !extent.is_power_of_two() {
                return Err(Error::argument(
                    NAME,
                    format!(
                        "the Triton programs range over the head and the page in powers of two: a \
                         head of {} and a page of {}",
                        extents.head_dim, extents.page_size
                    ),
                ));
            }
        }

        let group = extents.q_heads / extents.kv_heads;
        // Multi-query decode (`tokens > batch`, e.g. speculative verification) routes through the
        // prefill Triton program when running on non-trtllm caches, reading `cum_seq_lens_q`.
        let decode = args.phase == attention::Phase::Decode && extents.tokens == extents.batch;
        // A prefill's tile loads move whole vectors of the views `check` holds to a sixteen-byte
        // base; a decode states no alignment.
        let aligned = !decode;

        let mut constants = vec![
            ("out_ptr", typed(args.out.dtype, aligned)),
            ("query_ptr", typed(args.query.dtype, aligned)),
            ("key_ptr", typed(args.key.dtype, aligned)),
            ("value_ptr", typed(args.value.dtype, aligned)),
            ("key_scale_ptr", Value::of("*fp32")),
            ("value_scale_ptr", Value::of("*fp32")),
            ("page_table_ptr", typed(DType::I32, aligned)),
            ("seq_lens_ptr", typed(DType::I32, aligned)),
        ];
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
        constants.extend(strides.map(|name| (name, Value::of("i32"))));
        constants.extend([
            ("softmax_scale", Value::of("fp32")),
            ("HEAD_DIM", extents.head_dim.into()),
            ("PAGE", extents.page_size.into()),
            ("GROUP", group.into()),
            ("QUANTIZED", quantized.into()),
            ("OUT_BF16", out_bf16.into()),
        ]);

        let grid = if decode {
            // A `[page, head_dim]` block takes eight warps from 8192 elements, four below.
            let warps: i64 = if extents.page_size * extents.head_dim >= 8192 {
                8
            } else {
                4
            };
            constants.extend([
                ("num_warps", warps.into()),
                ("num_stages", DECODE_STAGES.into()),
            ]);
            LaunchGrid::new([extents.batch, extents.q_heads, 1])?
        } else {
            let (block_q, group_pad, tile) =
                prefill_tiles(extents.q_heads, extents.kv_heads, extents.head_dim);
            // The query and cache types one 16-bit type holds exactly are multiplied on the
            // tensor cores (`TENSOR_CORE_PAIRS`), with the scores in F16 for F16 queries.
            let tensor_cores = matches!(
                (args.query.dtype, args.key.dtype),
                (DType::BF16, DType::F8E4M3 | DType::BF16) | (DType::F16, DType::F8E4M3)
            );
            constants.extend([
                ("cum_seq_lens_q_ptr", Value::of("*i32")),
                ("max_q_len", Value::of("i32")),
                ("packed", Value::of("i32")),
                ("tokens", Value::of("i32")),
                ("rows", Value::of("i32")),
                ("BLOCK_Q", block_q.into()),
                ("GROUP_PAD", group_pad.into()),
                ("TILE", tile.into()),
                ("TENSOR_CORES", tensor_cores.into()),
                ("F16_SCORES", (args.query.dtype == DType::F16).into()),
                ("num_warps", PREFILL_WARPS.into()),
                ("num_stages", PREFILL_STAGES.into()),
            ]);
            // One program per query tile and key-value head. The rows' lengths are known only
            // on the device, so the first axis counts the tiles any split of `tokens` among
            // `batch` rows can need (`cdiv(tokens, BLOCK_Q) + batch`); a program whose number
            // no row's tile takes returns at once.
            LaunchGrid::new([
                extents.tokens.div_ceil(block_q) + extents.batch,
                extents.kv_heads,
                1,
            ])?
        };
        let module = compute::module(if decode { &DECODE } else { &PREFILL }, &constants)?;

        // The program's arguments in its parameter order: a prefill's row offsets come straight
        // after the lengths, its row bound, pack flag, token and row counts after the scale.
        let mut arguments = vec![
            Arg::Write(&args.out),
            Arg::Read(&args.query),
            Arg::Read(&args.key),
            Arg::Read(&args.value),
            Arg::Pointer(key_scale),
            Arg::Pointer(value_scale),
            Arg::Read(&args.page_table),
            Arg::Read(&args.seq_lens),
        ];
        if !decode {
            // Passed whether or not the batch is packed: `packed` is what the program branches
            // on, and an unpacked call leaves the pointer unread.
            arguments.push(Arg::Read(&args.cum_seq_lens_q));
        }
        for (view, axes) in [
            (&args.query, 3),
            (&args.key, 4),
            (&args.value, 4),
            (&args.out, 3),
        ] {
            arguments.extend((0..axes).map(|axis| Arg::U64(view.stride(axis))));
        }
        arguments.extend([
            Arg::U64(extents.max_pages),
            Arg::U64(extents.page_size),
            Arg::F32(args.scale),
        ]);
        if !decode {
            let max_q_len = match args.phase {
                attention::Phase::Prefill => extents.tokens,
                attention::Phase::Decode => extents.tokens / extents.batch,
            };
            let packed = args.phase == attention::Phase::Prefill && args.cum_seq_lens_q.numel() > 0;
            arguments.extend([
                Arg::U64(max_q_len),
                Arg::U32(u32::from(packed)),
                Arg::U64(extents.tokens),
                Arg::U64(extents.batch),
            ]);
        }
        compute::launch(&module, grid, &mut arguments)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The prefill tiles are `paged_attention.py`'s: 32 query heads over 4 of 128 make a group of
    /// eight, sixteen tokens a program and keys in tiles of 64; a head of 256 halves the tokens.
    #[test]
    fn the_prefill_tiles_follow_the_group_and_the_head() {
        assert_eq!(prefill_tiles(32, 4, 128), (16, 8, 64));
        assert_eq!(prefill_tiles(32, 4, 256), (8, 8, 32));
        assert_eq!(prefill_tiles(12, 4, 64), (32, 4, 128));
        assert_eq!(prefill_tiles(64, 1, 512), (1, 64, 16));
    }
}

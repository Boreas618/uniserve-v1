//! Paged attention execution (`paged_attention`, `staged_attention`), verification query staging
//! (`stage.py`), and tactic dispatch between trtllm-gen FMHA and Triton paged kernels.

use hlse::compute::{self, Arg, Constant, File, Grid, Source, Value};
use hlse::context::{self, Pages};
use hlse::kernel::Kernel;
use hlse::tensor::{DType, Tensor};
use hlse::{Error, Result, kernel_file};
use layers::ops::{
    DEFAULT_SPAN, KEYS, PagedAttention, PagedAttentionArgs, StagedAttention, StagedAttentionArgs,
    VALUES,
};

use crate::triton::{
    F32_ARG, F32_PTR_UNALIGNED, I32_ARG, I32_PTR, I32_PTR_UNALIGNED, I64_ARG, abi_dtype_name,
    native_dtype_code, ptr, ptr_unaligned,
};

use super::kv_write::{owned, write};
use super::scatter::{launch_unstage_inplace_bf16, try_launch_unstage_bf16};
use super::{
    AttentionTactic, Coords, Extents, Phase, heads_of, plane_of, rows_of, scale_of, stated,
    trtllm_matches, trtllm_serves, vector_strides, word,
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

/// Moves the rows of `source` into `target`, both `[rows · span, heads, head_dim]` with each
/// token's `width = heads · head_dim` elements contiguous: into the staged layout, each row's
/// `queries[r]` tokens at the end of its span, when `gather`, and back otherwise, every token
/// of a span past its row's queries then written as zero (`kernels/attention/stage.py`).
pub(super) fn stage(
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
    if !gather && try_launch_unstage_bf16(source, target, queries, (slots, span, width))? {
        return Ok(());
    }
    let dtype = source.dtype();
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
            ("PDL", Value::Bool(true)),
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

/// The paged attention of `query` over the layer's `keys` and `values` into `out`, with the
/// programs `tactic`, the cache and the extents select (the module documentation); `pre_staged`
/// when the caller staged a verification's queries for trtllm-gen's kernels.
fn attend(
    operator: &str,
    (tactic, pre_staged): (AttentionTactic, bool),
    (query, out): (&Tensor, &mut Tensor),
    (keys, values): (&Pages, &Pages),
    coords: Coords<'_>,
    scale: f32,
) -> Result<()> {
    let extents = extents(operator, query, out, (keys, values), coords)?;
    // The planes' element type decides whether they are read through scales, so a mismatch in
    // either direction is refused before any tactic reads them.
    let key_scaled = scale_of(operator, "keys", keys)?.is_some();
    let value_scale = scale_of(operator, "values", values)?;

    let capability = crate::triton::capability_major();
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

/// `query` attended on trtllm-gen's FMHA kernels into `out`, for a cache of the queries' own
/// 16-bit type: the context kernels over a packed step's offsets, the generation kernels over a
/// step of one stride, `span` queries a row aligned to the end of its keys (a decode's one, or
/// a verification's staged span).
fn launch_trtllm(
    query: &Tensor,
    (keys, values): (&Pages, &Pages),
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
    let codes = [dtype, keys.blocks.dtype(), out.dtype()].map(native_dtype_code);

    // The call takes two memories (`entry.cu`). Its split-KV scratch, whose exact bytes the
    // module's plan entry (`hlse_plan`) states for the shape, is a forward temporary
    // (`Tensor::temporary`), counted in the walk's peak. Its multi-CTA counters must read zero
    // at every launch and are returned to zero by the kernel, so they are the runner's device
    // state (`compute::state`), held zeroed for as long as the runner lives: no launch clears
    // them. On a meta pass (`!compute::loads_modules()`) no module loads, no workspace is
    // allocated and the runner lends no state.
    let mut args = vec![
        Arg::Write(out),
        Arg::Read(query),
        Arg::Read(&keys.blocks),
        Arg::Read(&values.blocks),
        Arg::from(0),
        Arg::from(0),
    ];
    let workspace_at = args.len();
    args.extend([Arg::from(0), Arg::from(0)]);
    let state_at = workspace_at + 1;
    args.extend([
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
    ]);
    let workspace_bytes_at = args.len();
    let state_bytes_at = workspace_bytes_at + 1;
    args.extend([
        Arg::from(0),
        Arg::from(0),
        Arg::from(codes[0]),
        Arg::from(codes[1]),
        Arg::from(codes[2]),
        Arg::from(phase as usize),
    ]);

    let workspace_bytes = match compute::loads_modules()? {
        true => usize::try_from(compute::plan(&module, &mut args)?.workspace_bytes)
            .map_err(|_| Error::new("paged_attention workspace exceeds the address space"))?,
        false => 0,
    };
    let mut workspace =
        (workspace_bytes > 0).then(|| Tensor::temporary(&[workspace_bytes], DType::U8));
    let mut state = compute::state(&module)?;
    let state_bytes = state
        .as_ref()
        .map_or(0, |state| state.shape().iter().product());
    args[workspace_at] = Arg::write_bound(workspace.as_mut());
    args[workspace_bytes_at] = Arg::from(workspace_bytes);
    // The counters' values after the call (zero again) are no part of its result: the call
    // clobbers them, and a comparison of two kernels compares no state.
    args[state_at] = match state.as_mut() {
        Some(state) => Arg::Clobber(state),
        None => Arg::from(0),
    };
    args[state_bytes_at] = Arg::from(state_bytes);

    compute::launch(&module, Grid::linear(1), &mut args)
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

/// Validates operand dtypes and power-of-two extents required by the Triton paged-attention
/// kernels, returning `(quantized, out_bf16)`.
fn validate_triton_operands(
    query: DType,
    cache: DType,
    out: DType,
    extents: Extents,
) -> Result<(bool, bool)> {
    const OPERATOR: &str = "paged_attention";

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
    let out_bf16 = match out {
        DType::Bf16 => true,
        DType::F16 => false,
        other => {
            return Err(Error::new(format!(
                "{OPERATOR}: the Triton programs write BF16 or F16, and the output is {other:?}"
            )));
        }
    };
    if !matches!(query, DType::Bf16 | DType::F16) {
        return Err(Error::new(format!(
            "{OPERATOR}: the Triton programs read BF16 or F16 queries, not {query:?}"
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
    Ok((quantized, out_bf16))
}

/// Shared compile-time constants common to both the Triton decode and prefill programs.
fn triton_base_constants(
    (query, cache, out): (DType, DType, DType),
    extents: Extents,
    window: usize,
    (decode, quantized, out_bf16): (bool, bool, bool),
) -> Vec<Constant> {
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
        ("out_ptr", typed(out)),
        ("query_ptr", typed(query)),
        ("key_ptr", typed(cache)),
        ("value_ptr", typed(cache)),
        ("key_scale_ptr", F32_PTR_UNALIGNED),
        ("value_scale_ptr", F32_PTR_UNALIGNED),
        ("page_table_ptr", table_pointer.clone()),
        ("seq_lens_ptr", table_pointer),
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
        ("GROUP", Value::from(extents.q_heads / extents.kv_heads)),
        ("QUANTIZED", Value::Bool(quantized)),
        ("OUT_BF16", Value::Bool(out_bf16)),
        // A compile-time window: each window a module of its own, and the unbounded one (zero)
        // free of the window's bounds and masks.
        ("WINDOW", Value::from(window)),
        ("PDL", Value::Bool(true)),
    ]);
    constants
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
    let cache = keys.blocks.dtype();
    let (quantized, out_bf16) =
        validate_triton_operands(query.dtype(), cache, out.dtype(), extents)?;
    let decode = extents.span == 1;
    let mut constants = triton_base_constants(
        (query.dtype(), cache, out.dtype()),
        extents,
        coords.window,
        (decode, quantized, out_bf16),
    );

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

/// Writes the step's keys and values into the layer's [`KEYS`] and [`VALUES`], then attends the
/// step's queries over the positions each row holds with the programs `tactic` selects
/// ([`write`], [`attend`]).
pub(super) struct BuiltinPagedAttention {
    pub(super) tactic: AttentionTactic,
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
            (&keys, &values),
            coords,
            a.scale,
        )
    }
}

/// Attends pre-staged queries over keys and values already written into `present`, skipping
/// `kv_write` and query staging copies, and optionally un-staging verification outputs.
pub(super) struct BuiltinStagedAttention {
    pub(super) tactic: AttentionTactic,
}

impl Kernel<StagedAttention> for BuiltinStagedAttention {
    fn launch(&self, a: StagedAttentionArgs<'_>) -> Result<()> {
        const NAME: &str = "staged_attention";

        let keys = context::pages(a.present, a.layer, KEYS)?;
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
        let capability = crate::triton::capability_major();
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
                    (&keys, &values),
                    coords,
                    a.scale,
                )?;
                let rows = tokens / coords.span;
                return launch_unstage_inplace_bf16(
                    NAME,
                    a.out,
                    coords.queries,
                    (rows, coords.span, width),
                );
            }
            let mut staged_out = Tensor::temporary(&[tokens, q_heads, head_dim], a.out.dtype());
            attend(
                NAME,
                (self.tactic, true),
                (a.query, &mut staged_out),
                (&keys, &values),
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
            (&keys, &values),
            coords,
            a.scale,
        )
    }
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

    use super::*;

    fn contiguous_strides(shape: &[usize]) -> Vec<u64> {
        let mut strides = vec![1u64; shape.len()];
        for i in (0..shape.len().saturating_sub(1)).rev() {
            strides[i] = strides[i + 1] * shape[i + 1] as u64;
        }
        strides
    }

    struct TempAlloc {
        handle: u32,
        shape: Vec<usize>,
        dtype: DType,
    }

    struct MockTrtllm {
        next_handle: u32,
        tensors: BTreeMap<u32, (Vec<u64>, Vec<u64>, DType)>,
        pages_handles: Vec<u32>,
        pages_numbers: Vec<u64>,
        loads_modules: bool,
        planned_workspace: u64,
        /// The bytes of the runner's call state the host lends (`compute::state`); `None` for a
        /// forward that has none.
        state_bytes: Option<usize>,
        state_handle: Rc<RefCell<Option<u32>>>,
        plan_calls: Rc<RefCell<Vec<Vec<Argument>>>>,
        launches: Rc<RefCell<Vec<Vec<Argument>>>>,
        temporaries: Rc<RefCell<Vec<TempAlloc>>>,
    }

    impl MockTrtllm {
        fn new(
            loads_modules: bool,
            planned_workspace: u64,
            state_bytes: Option<usize>,
            span: usize,
        ) -> Self {
            let mut mock = Self {
                next_handle: 10,
                tensors: BTreeMap::new(),
                pages_handles: Vec::new(),
                pages_numbers: vec![64, span as u64],
                loads_modules,
                planned_workspace,
                state_bytes,
                state_handle: Rc::new(RefCell::new(None)),
                plan_calls: Rc::new(RefCell::new(Vec::new())),
                launches: Rc::new(RefCell::new(Vec::new())),
                temporaries: Rc::new(RefCell::new(Vec::new())),
            };
            let blocks = mock.insert_raw(&[8, 64, 2, 128], DType::Bf16);
            let written = mock.insert_raw(&[8], DType::U8);
            let tables = mock.insert_raw(&[2, 4], DType::U32);
            let lengths = mock.insert_raw(&[2], DType::U32);
            let offsets = mock.insert_raw(&[3], DType::U32);
            let queries = mock.insert_raw(&[2], DType::U32);
            let slots = mock.insert_raw(&[2], DType::I64);
            let writable = mock.insert_raw(&[2, 4], DType::U32);
            mock.pages_handles = vec![
                blocks, 0, written, tables, lengths, offsets, queries, slots, writable, 0,
            ];
            mock
        }

        fn insert_raw(&mut self, shape: &[usize], dtype: DType) -> u32 {
            let id = self.next_handle;
            self.next_handle += 1;
            let strides = contiguous_strides(shape);
            let shape_u64: Vec<u64> = shape.iter().map(|&d| d as u64).collect();
            self.tensors.insert(id, (shape_u64, strides, dtype));
            id
        }

        fn insert(&mut self, shape: &[usize], dtype: DType) -> Tensor {
            Tensor::from_handle_raw(self.insert_raw(shape, dtype))
        }
    }

    impl Dispatcher for MockTrtllm {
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
                    Some("narrow") => {
                        let (axis, _start, len): (u32, u64, u64) = abi::decode(input)?;
                        let (mut shape, _, dtype) = self.tensors[&handle].clone();
                        shape[axis as usize] = len;
                        let usize_shape: Vec<usize> = shape.iter().map(|&d| d as usize).collect();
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
                        memory_bandwidth: 0,
                        bf16_throughput: None,
                        nvfp4_throughput: None,
                    }),
                    Some("loads_modules") => output(&self.loads_modules),
                    Some("tensor_temporary") => {
                        let (shape, dtype_code): (Vec<u64>, u32) = abi::decode(input)?;
                        let dtype = abi::dtype_of(dtype_code)
                            .ok_or_else(|| Error::new("invalid dtype code"))?;
                        let usize_shape: Vec<usize> = shape.iter().map(|&d| d as usize).collect();
                        let id = self.insert_raw(&usize_shape, dtype);
                        self.temporaries.borrow_mut().push(TempAlloc {
                            handle: id,
                            shape: usize_shape,
                            dtype,
                        });
                        output(&id)
                    }
                    Some("compile_module") => output(&100_u32),
                    other => Err(Error::new(format!("unexpected Device method {other:?}"))),
                },
                "Module" => match <dyn Module as Interface>::METHODS.get(idx).copied() {
                    Some("plan") => {
                        let (args,): (Vec<Argument>,) = abi::decode(input)?;
                        self.plan_calls.borrow_mut().push(args);
                        output(&self.planned_workspace)
                    }
                    Some("state") => {
                        let handle = match self.state_bytes {
                            Some(bytes) => {
                                let id = self.insert_raw(&[bytes], DType::U8);
                                *self.state_handle.borrow_mut() = Some(id);
                                id
                            }
                            None => 0,
                        };
                        output(&handle)
                    }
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
    fn trtllm_staged_attention_sizes_workspace_from_kernel_plan() {
        const WORKSPACE_ARG: usize = 6;
        const STATE_ARG: usize = 7;
        const WORKSPACE_BYTES_ARG: usize = 30;
        const STATE_BYTES_ARG: usize = 31;

        // Case 1: live/planning forward (`loads_modules = true`) queries `Module::plan` and
        // allocates the exact reported byte count as a U8 `Tensor::temporary`, and passes the
        // runner's call state (`compute::state`) whole as the counters it clobbers.
        {
            const PLANNED: u64 = 2_462_720;
            const STATE: usize = 4_736;
            let mut mock = MockTrtllm::new(true, PLANNED, Some(STATE), 1);
            let state_handle = Rc::clone(&mock.state_handle);
            let plan_calls = Rc::clone(&mock.plan_calls);
            let launches = Rc::clone(&mock.launches);
            let temporaries = Rc::clone(&mock.temporaries);
            let query = mock.insert(&[2, 8, 128], DType::Bf16);
            let mut out = mock.insert(&[2, 8, 128], DType::Bf16);
            let past = mock.insert(&[1], DType::U8);
            let mut present = mock.insert(&[1], DType::U8);
            let unbound = Tensor::unbound();
            test_objects::scope(Box::new(mock), || {
                BuiltinStagedAttention {
                    tactic: AttentionTactic::Trtllm,
                }
                .launch(StagedAttentionArgs {
                    query: &query,
                    past: &past,
                    present: &mut present,
                    layer: 0,
                    scale: 0.125,
                    max_kv_len: 256,
                    window: 0,
                    unstage: false,
                    lengths: &unbound,
                    offsets: &unbound,
                    queries: &unbound,
                    slots: &unbound,
                    span: DEFAULT_SPAN,
                    out: &mut out,
                })
                .expect("trtllm launch succeeds with plan-sized workspace");
            });
            let plans = plan_calls.borrow();
            assert_eq!(plans.len(), 1);
            assert_eq!(plans[0][WORKSPACE_ARG], Argument::Integer(0));
            assert_eq!(plans[0][WORKSPACE_BYTES_ARG], Argument::Integer(0));
            assert_eq!(plans[0][STATE_ARG], Argument::Integer(0));
            assert_eq!(plans[0][STATE_BYTES_ARG], Argument::Integer(0));

            let temps = temporaries.borrow();
            assert_eq!(temps.len(), 1);
            assert_eq!(temps[0].shape, vec![PLANNED as usize]);
            assert_eq!(temps[0].dtype, DType::U8);

            let launches = launches.borrow();
            assert_eq!(launches.len(), 1);
            assert_eq!(launches[0][WORKSPACE_ARG], Argument::Write(temps[0].handle));
            assert_eq!(
                launches[0][WORKSPACE_BYTES_ARG],
                Argument::Integer(i128::from(PLANNED))
            );
            let state = state_handle
                .borrow()
                .expect("the host lent the runner's state");
            assert_eq!(launches[0][STATE_ARG], Argument::Clobber(state));
            assert_eq!(
                launches[0][STATE_BYTES_ARG],
                Argument::Integer(STATE as i128)
            );
        }

        // Case 2: plan reports 0 bytes (e.g. context prefill or short-window decode) ->
        // no temporary workspace is allocated and launch receives null/0.
        {
            let mut mock = MockTrtllm::new(true, 0, Some(64), 1);
            let plan_calls = Rc::clone(&mock.plan_calls);
            let launches = Rc::clone(&mock.launches);
            let temporaries = Rc::clone(&mock.temporaries);
            let query = mock.insert(&[2, 8, 128], DType::Bf16);
            let mut out = mock.insert(&[2, 8, 128], DType::Bf16);
            let past = mock.insert(&[1], DType::U8);
            let mut present = mock.insert(&[1], DType::U8);
            let unbound = Tensor::unbound();
            test_objects::scope(Box::new(mock), || {
                BuiltinStagedAttention {
                    tactic: AttentionTactic::Trtllm,
                }
                .launch(StagedAttentionArgs {
                    query: &query,
                    past: &past,
                    present: &mut present,
                    layer: 0,
                    scale: 0.125,
                    max_kv_len: 256,
                    window: 512,
                    unstage: false,
                    lengths: &unbound,
                    offsets: &unbound,
                    queries: &unbound,
                    slots: &unbound,
                    span: DEFAULT_SPAN,
                    out: &mut out,
                })
                .expect("zero-workspace trtllm launch succeeds");
            });
            assert_eq!(plan_calls.borrow().len(), 1);
            assert!(temporaries.borrow().is_empty());
            let launches = launches.borrow();
            assert_eq!(launches.len(), 1);
            assert_eq!(launches[0][WORKSPACE_ARG], Argument::Integer(0));
            assert_eq!(launches[0][WORKSPACE_BYTES_ARG], Argument::Integer(0));
        }

        // Case 3: meta pass (`loads_modules = false`) skips `Module::plan` and allocates nothing.
        {
            let mut mock = MockTrtllm::new(false, 999_999, None, 1);
            let plan_calls = Rc::clone(&mock.plan_calls);
            let launches = Rc::clone(&mock.launches);
            let temporaries = Rc::clone(&mock.temporaries);
            let query = mock.insert(&[2, 8, 128], DType::Bf16);
            let mut out = mock.insert(&[2, 8, 128], DType::Bf16);
            let past = mock.insert(&[1], DType::U8);
            let mut present = mock.insert(&[1], DType::U8);
            let unbound = Tensor::unbound();
            test_objects::scope(Box::new(mock), || {
                BuiltinStagedAttention {
                    tactic: AttentionTactic::Trtllm,
                }
                .launch(StagedAttentionArgs {
                    query: &query,
                    past: &past,
                    present: &mut present,
                    layer: 0,
                    scale: 0.125,
                    max_kv_len: 256,
                    window: 0,
                    unstage: false,
                    lengths: &unbound,
                    offsets: &unbound,
                    queries: &unbound,
                    slots: &unbound,
                    span: DEFAULT_SPAN,
                    out: &mut out,
                })
                .expect("meta trtllm pass skips plan and allocates no workspace");
            });
            assert!(plan_calls.borrow().is_empty());
            assert!(temporaries.borrow().is_empty());
            let launches = launches.borrow();
            assert_eq!(launches.len(), 1);
            assert_eq!(launches[0][WORKSPACE_ARG], Argument::Integer(0));
            assert_eq!(launches[0][WORKSPACE_BYTES_ARG], Argument::Integer(0));
            // A meta forward launches nothing, and the base lends it no state.
            assert_eq!(launches[0][STATE_ARG], Argument::Integer(0));
            assert_eq!(launches[0][STATE_BYTES_ARG], Argument::Integer(0));
        }
    }
}

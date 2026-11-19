//! The kernels of `index_scores` and `indexed_attention`: one Triton program each.
//!
//! `index_scores` runs one program per block of a token's score row (`index_scores.py`), its
//! products on a `[heads, width] × [width, block]` tile in FP32; `indexed_attention` one program
//! per (query head, token) (`indexed_attention.py`), traversing the token's selection twice: once
//! for the softmax's maximum and normaliser, once for the sum of the values weighted by the
//! normalized probabilities rounded into the values' type.

use ops::attention::{IndexScores, IndexScoresArgs, IndexedAttention, IndexedAttentionArgs};
use ops::compute::{self, Arg, File, Source, Value};
use ops::{Error, Kernel, LaunchGrid, Operand, Registry, Result, abi};
use tensor::DType;

use crate::triton::pointer;

/// `index_scores`'s program.
const INDEX_SCORES: Source = Source::Triton {
    files: &[File {
        path: "index_scores.py",
        text: include_str!("index_scores.py"),
    }],
    module: "index_scores",
    kernel: "_index_scores_kernel",
};

/// `indexed_attention`'s program.
const INDEXED_ATTENTION: Source = Source::Triton {
    files: &[File {
        path: "indexed_attention.py",
        text: include_str!("indexed_attention.py"),
    }],
    module: "indexed_attention",
    kernel: "_indexed_attention_kernel",
};

/// The warps of either program.
const WARPS: i64 = 4;

/// The elements of a program's widest FP32 tile (a block of keys or of cached rows), which bounds
/// its rows for a wide head so that the tile stays in registers.
const TILE_ELEMENTS: u64 = 8192;

pub(super) fn register(registry: &mut Registry) {
    registry.kernel::<IndexScores, _>(crate::PACKAGE, "", IndexScoresTriton);
    registry.kernel::<IndexedAttention, _>(crate::PACKAGE, "", IndexedAttentionTriton);
}

/// A program extent: `value` rounded up to a power of two, at least sixteen, as a product's tile
/// takes it.
fn padded(value: u64) -> u64 {
    value.next_power_of_two().max(16)
}

/// The rows of a program's tile of `width`-element FP32 rows: as many as [`TILE_ELEMENTS`] holds,
/// between sixteen and `most`.
fn tile_rows(width: u64, most: u64) -> u64 {
    (TILE_ELEMENTS / width).clamp(16, most)
}

/// Checks the columns both operators address a request's pages by: the `[rows, max_pages]` u32
/// page table and the `[tokens]` u32 table row of each token. Returns `max_pages`.
fn check_table(
    operator: &'static str,
    table: &Operand,
    rows: &Operand,
    tokens: u64,
) -> Result<u64> {
    table.require_rank(operator, 2)?;
    let max_pages = table.dim(1);
    table
        .require_row(operator, DType::U32, max_pages)
        .map_err(|error| Error::argument(operator, format!("page table: {error}")))?;
    if !table.is_row_major() || max_pages == 0 {
        return Err(Error::argument(
            operator,
            "the page table is not contiguous rows of pages",
        ));
    }
    rows.require_shape(operator, &[tokens])
        .and_then(|()| rows.require_row(operator, DType::U32, tokens))
        .map_err(|error| Error::argument(operator, format!("rows: {error}")))?;
    Ok(max_pages)
}

/// Refuses a view that is not contiguous, by name: the programs address rows by their extents.
fn require_contiguous(operator: &'static str, views: &[(&str, &Operand)]) -> Result<()> {
    for (name, view) in views {
        if !view.is_row_major() {
            return Err(Error::argument(
                operator,
                format!("the {name} is not contiguous"),
            ));
        }
    }
    Ok(())
}

/// `index_scores` on its Triton program.
struct IndexScoresTriton;

impl Kernel<IndexScores> for IndexScoresTriton {
    fn launch(&self, args: IndexScoresArgs) -> Result<()> {
        const NAME: &str = "index_scores";

        args.query.require_rank(NAME, 3)?;
        let (tokens, heads, width) = (args.query.dim(0), args.query.dim(1), args.query.dim(2));
        args.query.require_row(NAME, args.query.dtype, width)?;
        args.keys.require_rank(NAME, 3)?;
        let (pages, groups) = (args.keys.dim(0), args.keys.dim(1));
        args.keys.require_shape(NAME, &[pages, groups, width])?;
        args.keys.require_row(NAME, args.keys.dtype, width)?;
        if heads == 0 || width == 0 || groups == 0 {
            return Err(Error::argument(
                NAME,
                format!("{heads} index heads of {width} elements over pages of {groups} keys"),
            ));
        }

        let max_pages = check_table(NAME, &args.page_table, &args.rows, tokens)?;
        args.visible
            .require_shape(NAME, &[tokens])
            .and_then(|()| args.visible.require_row(NAME, DType::U32, tokens))
            .map_err(|error| Error::argument(NAME, format!("visible: {error}")))?;
        let columns = max_pages * groups;
        args.out.require_shape(NAME, &[tokens, columns])?;
        args.out.require_row(NAME, DType::F32, columns)?;
        require_contiguous(
            NAME,
            &[
                ("query", &args.query),
                ("keys", &args.keys),
                ("out", &args.out),
            ],
        )?;

        let width_pad = padded(width);
        let block = tile_rows(width_pad, 64);
        let module = compute::module(
            &INDEX_SCORES,
            &[
                ("query", pointer(args.query.dtype, false)),
                ("keys", pointer(args.keys.dtype, false)),
                ("page_table", pointer(DType::I32, false)),
                ("rows", pointer(DType::I32, false)),
                ("visible", pointer(DType::I32, false)),
                ("out", pointer(DType::F32, false)),
                ("max_pages", Value::of("i32")),
                ("HEADS", heads.into()),
                ("HEADS_PAD", padded(heads).into()),
                ("WIDTH", width.into()),
                ("WIDTH_PAD", width_pad.into()),
                ("GROUPS", groups.into()),
                ("BLOCK", block.into()),
                ("num_warps", WARPS.into()),
            ],
        )?;
        compute::launch(
            &module,
            LaunchGrid::new([columns.div_ceil(block), tokens, 1])?,
            &mut [
                Arg::Read(&args.query),
                Arg::Read(&args.keys),
                Arg::Read(&args.page_table),
                Arg::Read(&args.rows),
                Arg::Read(&args.visible),
                Arg::Write(&args.out),
                Arg::U64(max_pages),
            ],
        )
    }
}

/// `indexed_attention` on its Triton program.
struct IndexedAttentionTriton;

impl Kernel<IndexedAttention> for IndexedAttentionTriton {
    fn launch(&self, args: IndexedAttentionArgs) -> Result<()> {
        const NAME: &str = "indexed_attention";

        args.query.require_rank(NAME, 3)?;
        let (tokens, heads, head_dim) = (args.query.dim(0), args.query.dim(1), args.query.dim(2));
        for (name, view) in [("query", &args.query), ("out", &args.out)] {
            view.require_shape(NAME, &[tokens, heads, head_dim])
                .and_then(|()| view.require_row(NAME, args.query.dtype, head_dim))
                .map_err(|error| Error::argument(NAME, format!("{name}: {error}")))?;
        }

        args.key.require_rank(NAME, 4)?;
        let (pages, page, kv_heads) = (args.key.dim(0), args.key.dim(1), args.key.dim(2));
        for (name, view) in [("key", &args.key), ("value", &args.value)] {
            view.require_shape(NAME, &[pages, page, kv_heads, head_dim])
                .and_then(|()| view.require_row(NAME, args.key.dtype, head_dim))
                .map_err(|error| Error::argument(NAME, format!("{name}: {error}")))?;
        }
        if !matches!(args.key.dtype, DType::BF16 | DType::F16 | DType::F32) {
            return Err(Error::argument(
                NAME,
                format!(
                    "the program reads a BF16, F16 or F32 cache, not {}",
                    abi::name(args.key.dtype)
                ),
            ));
        }
        if kv_heads == 0
            || heads == 0
            || !heads.is_multiple_of(kv_heads)
            || head_dim == 0
            || page == 0
        {
            return Err(Error::argument(
                NAME,
                format!(
                    "{heads} query heads over {kv_heads} key/value heads of {head_dim}, in pages \
                     of {page} tokens"
                ),
            ));
        }

        let max_pages = check_table(NAME, &args.page_table, &args.rows, tokens)?;
        args.selection.require_rank(NAME, 2)?;
        let columns = args.selection.dim(1);
        args.selection
            .require_shape(NAME, &[tokens, columns])
            .and_then(|()| args.selection.require_row(NAME, DType::I32, columns))
            .map_err(|error| Error::argument(NAME, format!("selection: {error}")))?;
        if columns == 0 {
            return Err(Error::argument(
                NAME,
                "a selection row names at least one column",
            ));
        }
        require_contiguous(
            NAME,
            &[
                ("query", &args.query),
                ("key", &args.key),
                ("value", &args.value),
                ("selection", &args.selection),
                ("out", &args.out),
            ],
        )?;

        let dim_pad = padded(head_dim);
        let module = compute::module(
            &INDEXED_ATTENTION,
            &[
                ("query", pointer(args.query.dtype, false)),
                ("key", pointer(args.key.dtype, false)),
                ("value", pointer(args.value.dtype, false)),
                ("page_table", pointer(DType::I32, false)),
                ("rows", pointer(DType::I32, false)),
                ("selection", pointer(DType::I32, false)),
                ("out", pointer(args.out.dtype, false)),
                ("max_pages", Value::of("i32")),
                ("columns", Value::of("i32")),
                ("scale", Value::of("fp32")),
                ("HEADS", heads.into()),
                ("KV_HEADS", kv_heads.into()),
                ("HEAD_DIM", head_dim.into()),
                ("DIM_PAD", dim_pad.into()),
                ("PAGE", page.into()),
                ("BLOCK_N", tile_rows(dim_pad, 64).into()),
                ("num_warps", WARPS.into()),
            ],
        )?;
        compute::launch(
            &module,
            LaunchGrid::new([heads, tokens, 1])?,
            &mut [
                Arg::Read(&args.query),
                Arg::Read(&args.key),
                Arg::Read(&args.value),
                Arg::Read(&args.page_table),
                Arg::Read(&args.rows),
                Arg::Read(&args.selection),
                Arg::Write(&args.out),
                Arg::U64(max_pages),
                Arg::U64(columns),
                Arg::F32(args.scale),
            ],
        )
    }
}

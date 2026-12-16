//! Sparse indexed attention kernels: index-key scoring (`index_scores`) and selection-gathered
//! attention (`indexed_attention`) over dense and per-block-scaled E4M3 paged caches.

use hlse::compute::{self, Arg, Grid, Source, Value};
use hlse::context::{self, Pages};
use hlse::kernel::Kernel;
use hlse::tensor::{DType, Tensor};
use hlse::{Error, Result, kernel_file};
use layers::ops::{
    INDEX_KEYS, IndexScores, IndexScoresArgs, IndexedAttention, IndexedAttentionArgs, KEYS, VALUES,
};

use crate::triton::{
    F32_ARG, F32_PTR_UNALIGNED, I32_ARG, I32_PTR_UNALIGNED, I64_ARG, ptr_unaligned,
};

use super::{block_stride, column, contiguous, plane_of, scale_of};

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

/// The warps of the indexed attention programs.
///
/// The scaled E4M3 program keeps both `weights` (`[BLOCK_M, BLOCK_N]`) and `values`
/// (`[BLOCK_N, DIM_PAD]`) and its `accumulator` in FP32 (`input_precision="ieee"`) across
/// `INDEXED_STAGES` pipelined tiles. Running four warps maps the four 8-column MMA tiles of
/// `BLOCK_N = 32` one per warp so `tl.sum(probabilities, axis=1)` reduces in a balanced
/// `log2(32)`-deep butterfly tree (matching `num_warps >= 4` bit-for-bit) and keeps the FP32
/// tile state in registers instead of collapsing to 64 regs/thread with multi-KiB stack spills
/// as `num_warps = 1` does.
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
/// takes and the tiles its loads run ahead (`INDEXED_WARPS` maps the four 8-column MMA tiles
/// of `INDEXED_TILE = 32` one per warp).
const INDEXED_TILE: usize = 32;
const INDEXED_STAGES: i64 = 2;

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
pub(super) struct BuiltinIndexScores;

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
                ("PDL", Value::Bool(true)),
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
pub(super) struct BuiltinIndexedAttention;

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
                    ("PDL", Value::Bool(true)),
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
                ("PDL", Value::Bool(true)),
                ("num_warps", Value::Integer(INDEXED_WARPS)),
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

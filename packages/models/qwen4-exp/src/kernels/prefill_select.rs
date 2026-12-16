//! Native CUDA kernels for fused prefill sparse-indexer preparation, row-sharded MMA scoring +
//! exact ascending top-512 selection, and selection expansion (`kernels/prefill_select.cu`).

use hlse::compute::{self, Arg, Grid, Module, Source};
use hlse::context;
use hlse::kernel::Kernel;
use hlse::tensor::{DType, Tensor};
use hlse::{Error, Result, kernel_file, register};
use layers::ops::{INDEX_KEYS, RING_KEYS, RING_POSITIONS};

use crate::fused::ops::{
    PrefillIndexExpand, PrefillIndexExpandArgs, PrefillIndexPrepare, PrefillIndexPrepareArgs,
    PrefillIndexTopK, PrefillIndexTopKArgs,
};

use super::{expect_contiguous, require_capability_at_least};

const SOURCE: Source = Source::Cuda {
    files: &[
        kernel_file!("build.py", "prefill_select_build.py"),
        kernel_file!("prefill_select.cu", "prefill_select.cu"),
        kernel_file!("prefill_select.h", "prefill_select.h"),
        kernel_file!(
            "vendor/vllm/topk_histogram_4096.cuh",
            "qsa/vendor/vllm/topk_histogram_4096.cuh"
        ),
        kernel_file!(
            "vendor/vllm/topk_histogram_4096_overflow.cuh",
            "qsa/vendor/vllm/topk_histogram_4096_overflow.cuh"
        ),
    ],
    module: "build",
};

const INDEX_HEADS: usize = 4;
const INDEX_DIM: usize = 128;
const COMPRESS_RATIO: usize = 4;
const PROJ_COLS: usize = (INDEX_HEADS + 1) * INDEX_DIM;
const ROPE_PAIRS: usize = 32;
const BLOCK_TOPK: usize = 512;
const SELECTION: usize = BLOCK_TOPK * COMPRESS_RATIO + (COMPRESS_RATIO - 1);

/// Selection column thresholds matching `kernels/prefill_select.cu`.
const HISTOGRAM_COLUMNS: usize = 20_480;
const RADIX_COLUMNS: usize = 65_536;
const RADIX_BINS: usize = 4_096;
const RADIX_MAX_VECTORS: usize = 4;
const RADIX_MIN_PARTS: usize = 2;
const RADIX_MAX_PARTS: usize = 16;

/// Upper bound on temporary FP32 score buffer per sub-chunk (`256 MiB`, matching `deepseek-v41`'s
/// `INDEX_SCORES_BUDGET_BYTES` so even huge prefill chunks never OOM while TP4 `2048`-token chunks
/// at 128K context (`71 MiB`) run in one single pass).
const SCORE_BUDGET_BYTES: usize = 256 * 1024 * 1024;

#[derive(Clone, Copy)]
enum Stage {
    Prepare = 1,
    TopK = 2,
    Expand = 3,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SelectMode {
    Histogram = 1,
    Radix = 2,
    Partition = 3,
}

/// Fields of `hlse_prefill_select_call` (`kernels/prefill_select.h`) in exact declaration order.
#[derive(Clone, Copy)]
enum Field {
    Stage,
    Tokens,
    Multiprocessors,
    Projected,
    QLayernorm,
    KLayernorm,
    Cos,
    Sin,
    InvFreq,
    Coordinates,
    Position,
    Entry,
    StateEntry,
    Live,
    Leading,
    Trailing,
    Slots,
    RingOverride,
    Queries,
    IndexQuery,
    IndexKeys,
    IndexStride,
    GroupsPerBlock,
    IndexTables,
    TableEntries,
    IndexWidth,
    IndexWritten,
    RingKeys,
    RingPositions,
    RingKeyPages,
    RingPosPages,
    TokenKeyPages,
    TokenPosPages,
    Capacity,
    Lanes,
    Axes,
    EpsBits,
    MropeInterleaved,
    MropeHalf0,
    MropeHalf1,
    MropeHalf2,
    MropeHalf3,
    RowStart,
    LocalRows,
    SubStart,
    SubEnd,
    Columns,
    SelectMode,
    RadixParts,
    TopWidth,
    FillTailStart,
    Scores,
    TopScores,
    TopIndices,
    BestOut,
    Selection,
}

const FIELDS: usize = Field::Selection as usize + 1;

struct Launch<'a> {
    args: Vec<Arg<'a>>,
}

impl<'a> Launch<'a> {
    fn new(stage: Stage) -> Self {
        let mut args: Vec<Arg<'a>> = (0..FIELDS).map(|_| Arg::from(0usize)).collect();
        args[Field::Stage as usize] = Arg::from(stage as usize);
        Self { args }
    }

    fn read(mut self, field: Field, tensor: &'a Tensor) -> Self {
        self.args[field as usize] = Arg::Read(tensor);
        self
    }

    fn write(mut self, field: Field, tensor: &'a mut Tensor) -> Self {
        self.args[field as usize] = Arg::Write(tensor);
        self
    }

    fn bound(self, field: Field, tensor: &'a Tensor) -> Self {
        match tensor.is_bound() {
            true => self.read(field, tensor),
            false => self,
        }
    }

    fn bound_mut(self, field: Field, tensor: &'a mut Tensor) -> Self {
        match tensor.is_bound() {
            true => self.write(field, tensor),
            false => self,
        }
    }

    fn integer(mut self, field: Field, value: usize) -> Self {
        self.args[field as usize] = Arg::from(value);
        self
    }

    fn run(mut self, module: &Module) -> Result<()> {
        compute::launch(module, Grid::linear(1), &mut self.args)
    }
}

fn module() -> Result<Module> {
    compute::module(SOURCE, &[])
}

fn index_block_stride(operator: &str, blocks: &Tensor) -> Result<(usize, usize)> {
    let shape = blocks.shape();
    let strides = blocks.strides();
    if shape.len() != 3
        || shape[2] != INDEX_DIM
        || strides[2] != 1
        || strides[1] != INDEX_DIM
        || shape[1] == 0
    {
        return Err(Error::new(format!(
            "{operator}: index keys are {shape:?} at strides {strides:?}, \
             [blocks, groups_per_block, {INDEX_DIM}] contiguous per block expected"
        )));
    }
    Ok((shape[1], strides[0]))
}

const fn clamp_usize(value: usize, low: usize, high: usize) -> usize {
    if value < low {
        low
    } else if value > high {
        high
    } else {
        value
    }
}

/// Plans the top-512 selection mode and cluster block count (`parts` in `{2, 4, 8, 16}` for radix
/// mode, `0` otherwise) from the index column count, sub-chunk row count, and SM count.
const fn plan_select(columns: usize, sub_rows: usize, sms: usize) -> (SelectMode, usize) {
    if columns <= HISTOGRAM_COLUMNS {
        (SelectMode::Histogram, 0)
    } else if columns <= RADIX_COLUMNS {
        let min_parts = clamp_usize(
            columns
                .div_ceil(RADIX_MAX_VECTORS * RADIX_BINS)
                .next_power_of_two(),
            RADIX_MIN_PARTS,
            RADIX_MAX_PARTS,
        );
        let single_vec_parts = clamp_usize(
            columns.div_ceil(RADIX_BINS).next_power_of_two(),
            min_parts,
            RADIX_MAX_PARTS,
        );
        let rows = if sub_rows == 0 { 1 } else { sub_rows };
        let per_row_budget = clamp_usize(sms / rows, RADIX_MIN_PARTS, RADIX_MAX_PARTS);
        let wave_parts = 1usize << per_row_budget.ilog2();
        let capped = if wave_parts < single_vec_parts {
            wave_parts
        } else {
            single_vec_parts
        };
        let parts = if capped < min_parts {
            min_parts
        } else {
            capped
        };
        (SelectMode::Radix, parts)
    } else {
        (SelectMode::Partition, 0)
    }
}

/// Computes the maximum number of rows scored per sub-chunk so temporary FP32 scores stay within
/// [`SCORE_BUDGET_BYTES`], rounded down to whole 16-token tiles when `rows > 16`.
const fn score_tile_rows(my_rows: usize, columns: usize) -> usize {
    if my_rows == 0 || columns == 0 {
        return my_rows;
    }
    let row_bytes = columns.saturating_mul(std::mem::size_of::<f32>());
    let raw = SCORE_BUDGET_BYTES / row_bytes;
    let budget_rows = if raw > 0 { raw } else { 1 };
    if budget_rows >= my_rows {
        my_rows
    } else if budget_rows >= 16 {
        budget_rows & !15
    } else {
        budget_rows
    }
}

struct NativePrefillIndexPrepare;

impl Kernel<PrefillIndexPrepare> for NativePrefillIndexPrepare {
    fn launch(&self, a: PrefillIndexPrepareArgs<'_>) -> Result<()> {
        const OP: &str = "qwen4_prefill_index_prepare";
        let sms = require_capability_at_least(OP, 10, 0)?.multiprocessors as usize;
        let tokens = a.projected.len();
        let mut index_query = Tensor::temporary(&[tokens, INDEX_HEADS, INDEX_DIM], DType::Bf16);
        if tokens == 0 {
            *a.index_query = index_query;
            return Ok(());
        }

        let axes = a.coordinates.shape()[0];
        let lanes = axes.max(1).next_power_of_two();
        if !(1..=4).contains(&axes) || a.capacity == 0 {
            return Err(Error::new(format!(
                "{OP}: unsupported axes={axes} capacity={}",
                a.capacity
            )));
        }

        expect_contiguous(
            OP,
            "projected",
            a.projected,
            &[tokens, PROJ_COLS],
            DType::Bf16,
        )?;
        expect_contiguous(OP, "q_layernorm", a.q_layernorm, &[INDEX_DIM], DType::Bf16)?;
        expect_contiguous(OP, "k_layernorm", a.k_layernorm, &[INDEX_DIM], DType::Bf16)?;
        expect_contiguous(OP, "cos", a.cos, &[tokens, ROPE_PAIRS], DType::F32)?;
        expect_contiguous(OP, "sin", a.sin, &[tokens, ROPE_PAIRS], DType::F32)?;
        expect_contiguous(OP, "inv_freq", a.inv_freq, &[ROPE_PAIRS], DType::F32)?;
        expect_contiguous(
            OP,
            "coordinates",
            a.coordinates,
            &[axes, tokens],
            DType::I32,
        )?;
        expect_contiguous(OP, "position", a.position, &[tokens], DType::I32)?;
        expect_contiguous(OP, "entry", a.entry, &[tokens], DType::U32)?;
        expect_contiguous(OP, "state_entry", a.state_entry, &[tokens], DType::U32)?;
        expect_contiguous(OP, "live", a.live, &[tokens], DType::U8)?;
        expect_contiguous(OP, "leading", a.leading, &[tokens], DType::I32)?;
        expect_contiguous(OP, "trailing", a.trailing, &[tokens], DType::I32)?;
        expect_contiguous(OP, "slots", a.slots, &[tokens], DType::I64)?;
        if a.ring_override.is_bound() {
            expect_contiguous(OP, "ring_override", a.ring_override, &[tokens], DType::U32)?;
        }

        let mut index = context::pages(a.kv_present, a.layer, INDEX_KEYS)?;
        if index.blocks.dtype() != DType::Bf16 {
            return Err(Error::new(format!(
                "{OP}: index keys must be BF16, got {:?}",
                index.blocks.dtype()
            )));
        }
        let (groups_per_block, index_stride) = index_block_stride(OP, &index.blocks)?;
        let [table_entries, index_width] = index.tables.shape()[..] else {
            return Err(Error::new(format!(
                "{OP}: index tables are {:?}, [entries, width] expected",
                index.tables.shape()
            )));
        };
        if table_entries == 0 || index_width == 0 {
            return Err(Error::new(format!(
                "{OP}: empty index tables {:?}",
                index.tables.shape()
            )));
        }

        let mut ring_keys = context::field(a.ring_present, a.layer, RING_KEYS)?;
        let mut ring_positions = context::field(a.ring_present, a.layer, RING_POSITIONS)?;
        if ring_keys.arena.dtype() != DType::Bf16 || ring_positions.arena.dtype() != DType::I32 {
            return Err(Error::new(format!(
                "{OP}: ring dtypes must be (BF16, I32), got ({:?}, {:?})",
                ring_keys.arena.dtype(),
                ring_positions.arena.dtype()
            )));
        }
        let key_row_bytes = INDEX_DIM * DType::Bf16.size();
        let pos_row_bytes = lanes * DType::I32.size();
        if !context::PAGE_ALIGN.is_multiple_of(key_row_bytes)
            || !context::PAGE_ALIGN.is_multiple_of(pos_row_bytes)
        {
            return Err(Error::new(format!(
                "{OP}: ring row bytes ({key_row_bytes}, {pos_row_bytes}) must divide {}",
                context::PAGE_ALIGN
            )));
        }

        let prog = module()?;
        Launch::new(Stage::Prepare)
            .integer(Field::Tokens, tokens)
            .integer(Field::Multiprocessors, sms)
            .read(Field::Projected, a.projected)
            .read(Field::QLayernorm, a.q_layernorm)
            .read(Field::KLayernorm, a.k_layernorm)
            .read(Field::Cos, a.cos)
            .read(Field::Sin, a.sin)
            .read(Field::InvFreq, a.inv_freq)
            .read(Field::Coordinates, a.coordinates)
            .read(Field::Position, a.position)
            .read(Field::Entry, a.entry)
            .read(Field::StateEntry, a.state_entry)
            .read(Field::Live, a.live)
            .read(Field::Leading, a.leading)
            .read(Field::Trailing, a.trailing)
            .read(Field::Slots, a.slots)
            .bound(Field::RingOverride, a.ring_override)
            .bound(Field::Queries, a.queries)
            .write(Field::IndexQuery, &mut index_query)
            .write(Field::IndexKeys, &mut index.blocks)
            .integer(Field::IndexStride, index_stride)
            .integer(Field::GroupsPerBlock, groups_per_block)
            .read(Field::IndexTables, &index.tables)
            .integer(Field::TableEntries, table_entries)
            .integer(Field::IndexWidth, index_width)
            .bound_mut(Field::IndexWritten, &mut index.written)
            .write(Field::RingKeys, &mut ring_keys.arena)
            .write(Field::RingPositions, &mut ring_positions.arena)
            .read(Field::RingKeyPages, &ring_keys.pages)
            .read(Field::RingPosPages, &ring_positions.pages)
            .bound(Field::TokenKeyPages, &ring_keys.token_pages)
            .bound(Field::TokenPosPages, &ring_positions.token_pages)
            .integer(Field::Capacity, a.capacity)
            .integer(Field::Lanes, lanes)
            .integer(Field::Axes, axes)
            .integer(Field::EpsBits, a.eps_bits)
            .integer(Field::MropeInterleaved, a.mrope_interleaved)
            .integer(Field::MropeHalf0, a.mrope_half_0)
            .integer(Field::MropeHalf1, a.mrope_half_1)
            .integer(Field::MropeHalf2, a.mrope_half_2)
            .integer(Field::MropeHalf3, a.mrope_half_3)
            .run(&prog)?;

        *a.index_query = index_query;
        Ok(())
    }
}

struct NativePrefillIndexTopK;

impl Kernel<PrefillIndexTopK> for NativePrefillIndexTopK {
    fn launch(&self, a: PrefillIndexTopKArgs<'_>) -> Result<()> {
        const OP: &str = "qwen4_prefill_index_topk";
        let sms = require_capability_at_least(OP, 10, 0)?.multiprocessors as usize;
        let tokens = a.index_query.len();
        let local_rows = a.local_rows;
        if a.row_start > a.row_end || a.row_end > tokens || a.row_end - a.row_start > local_rows {
            return Err(Error::new(format!(
                "{OP}: invalid slice [{}..{}) for tokens={tokens}, local_rows={local_rows}",
                a.row_start, a.row_end
            )));
        }

        let mut best_out = Tensor::temporary(&[local_rows, BLOCK_TOPK], DType::I32);
        if local_rows == 0 {
            *a.best_out = best_out;
            return Ok(());
        }

        expect_contiguous(
            OP,
            "index_query",
            a.index_query,
            &[tokens, INDEX_HEADS, INDEX_DIM],
            DType::Bf16,
        )?;
        expect_contiguous(OP, "position", a.position, &[tokens], DType::I32)?;
        expect_contiguous(OP, "entry", a.entry, &[tokens], DType::U32)?;
        expect_contiguous(OP, "live", a.live, &[tokens], DType::U8)?;

        let index = context::pages(a.kv_present, a.layer, INDEX_KEYS)?;
        if index.blocks.dtype() != DType::Bf16 {
            return Err(Error::new(format!(
                "{OP}: index keys must be BF16, got {:?}",
                index.blocks.dtype()
            )));
        }
        let (groups_per_block, index_stride) = index_block_stride(OP, &index.blocks)?;
        let [_, index_width] = index.tables.shape()[..] else {
            return Err(Error::new(format!(
                "{OP}: index tables are {:?}",
                index.tables.shape()
            )));
        };
        let columns = index_width * groups_per_block;
        if columns == 0 {
            return Err(Error::new(format!("{OP}: zero index columns")));
        }

        let prog = module()?;
        let my_rows = a.row_end - a.row_start;
        if my_rows == 0 {
            // Rank has only padding rows past `tokens`: fill all `local_rows` with `-1`.
            Launch::new(Stage::TopK)
                .integer(Field::Tokens, tokens)
                .integer(Field::Multiprocessors, sms)
                .integer(Field::RowStart, a.row_start)
                .integer(Field::LocalRows, local_rows)
                .integer(Field::SubStart, a.row_start)
                .integer(Field::SubEnd, a.row_start)
                .integer(Field::Columns, columns)
                .integer(Field::FillTailStart, 0)
                .write(Field::BestOut, &mut best_out)
                .run(&prog)?;
            *a.best_out = best_out;
            return Ok(());
        }

        let tile = score_tile_rows(my_rows, columns);
        let mut sub_start = a.row_start;
        while sub_start < a.row_end {
            let sub_end = (sub_start + tile).min(a.row_end);
            let sub_len = sub_end - sub_start;
            let is_last = sub_end == a.row_end;
            let fill_tail_start = if is_last { my_rows } else { local_rows };

            let (mode, parts) = plan_select(columns, sub_len, sms);
            let mut scores = Tensor::temporary(&[sub_len, columns], DType::F32);
            let top_width = columns.div_ceil(RADIX_BINS) * BLOCK_TOPK;
            let (mut top_scores, mut top_indices) = match mode == SelectMode::Partition {
                true => (
                    Tensor::temporary(&[2, sub_len, top_width], DType::F32),
                    Tensor::temporary(&[2, sub_len, top_width], DType::I32),
                ),
                false => (Tensor::unbound(), Tensor::unbound()),
            };

            Launch::new(Stage::TopK)
                .integer(Field::Tokens, tokens)
                .integer(Field::Multiprocessors, sms)
                .read(Field::IndexQuery, a.index_query)
                .read(Field::IndexKeys, &index.blocks)
                .integer(Field::IndexStride, index_stride)
                .integer(Field::GroupsPerBlock, groups_per_block)
                .read(Field::IndexTables, &index.tables)
                .integer(Field::IndexWidth, index_width)
                .read(Field::Position, a.position)
                .read(Field::Entry, a.entry)
                .read(Field::Live, a.live)
                .integer(Field::RowStart, a.row_start)
                .integer(Field::LocalRows, local_rows)
                .integer(Field::SubStart, sub_start)
                .integer(Field::SubEnd, sub_end)
                .integer(Field::Columns, columns)
                .integer(Field::SelectMode, mode as usize)
                .integer(Field::RadixParts, parts)
                .integer(Field::TopWidth, top_width)
                .integer(Field::FillTailStart, fill_tail_start)
                .write(Field::Scores, &mut scores)
                .bound_mut(Field::TopScores, &mut top_scores)
                .bound_mut(Field::TopIndices, &mut top_indices)
                .write(Field::BestOut, &mut best_out)
                .run(&prog)?;

            sub_start = sub_end;
        }

        *a.best_out = best_out;
        Ok(())
    }
}

struct NativePrefillIndexExpand;

impl Kernel<PrefillIndexExpand> for NativePrefillIndexExpand {
    fn launch(&self, a: PrefillIndexExpandArgs<'_>) -> Result<()> {
        const OP: &str = "qwen4_prefill_index_expand";
        let sms = require_capability_at_least(OP, 10, 0)?.multiprocessors as usize;
        let tokens = a.best.len();
        let mut selection = Tensor::temporary(&[tokens, SELECTION], DType::I32);
        if tokens == 0 {
            *a.selection = selection;
            return Ok(());
        }

        expect_contiguous(OP, "best", a.best, &[tokens, BLOCK_TOPK], DType::I32)?;
        expect_contiguous(OP, "position", a.position, &[tokens], DType::I32)?;
        expect_contiguous(OP, "live", a.live, &[tokens], DType::U8)?;

        let prog = module()?;
        Launch::new(Stage::Expand)
            .integer(Field::Tokens, tokens)
            .integer(Field::Multiprocessors, sms)
            .read(Field::BestOut, a.best)
            .read(Field::Position, a.position)
            .read(Field::Live, a.live)
            .write(Field::Selection, &mut selection)
            .run(&prog)?;

        *a.selection = selection;
        Ok(())
    }
}

pub(super) fn register() {
    register::kernel::<PrefillIndexPrepare>("", NativePrefillIndexPrepare);
    register::kernel::<PrefillIndexTopK>("", NativePrefillIndexTopK);
    register::kernel::<PrefillIndexExpand>("", NativePrefillIndexExpand);
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;

    #[test]
    fn plan_select_covers_all_column_regimes_within_capacity() {
        assert_eq!(plan_select(4_096, 512, 148), (SelectMode::Histogram, 0));
        assert_eq!(plan_select(20_480, 512, 148), (SelectMode::Histogram, 0));

        for sms in [64, 148, 160] {
            for &(columns, rows) in &[
                (20_481, 512),
                (32_768, 512),
                (34_816, 512),
                (65_536, 512),
                (34_816, 16),
            ] {
                let (mode, parts) = plan_select(columns, rows, sms);
                assert_eq!(mode, SelectMode::Radix);
                assert!(matches!(parts, 2 | 4 | 8 | 16));
                assert!(
                    columns <= RADIX_MAX_VECTORS * RADIX_BINS * parts,
                    "columns={columns} exceeds radix capacity at parts={parts}"
                );
            }
        }

        assert_eq!(plan_select(65_537, 512, 148), (SelectMode::Partition, 0));
        assert_eq!(plan_select(131_072, 512, 148), (SelectMode::Partition, 0));
    }

    #[test]
    fn score_tile_rows_keeps_scores_within_budget_and_single_pass_at_tp4_128k() {
        // TP4 2048 tokens -> 512 rows/rank at 139,264/4 = 34,816 groups (~71 MiB <= 256 MiB).
        assert_eq!(score_tile_rows(512, 34_816), 512);
        // TP4 4096 tokens -> 1024 rows/rank (~142 MiB <= 256 MiB).
        assert_eq!(score_tile_rows(1_024, 34_816), 1_024);
        // Huge unsharded 16K prefill at 34,816 groups tiles to whole 16-token tiles <= 256 MiB.
        let tiled = score_tile_rows(16_384, 34_816);
        assert!(tiled > 0 && tiled < 16_384 && tiled.is_multiple_of(16));
        assert!(tiled * 34_816 * 4 <= SCORE_BUDGET_BYTES);
    }

    #[test]
    fn abi_field_count_matches_build_script_signature() {
        let build_py = include_str!("../../kernels/prefill_select_build.py");
        let py_fields = build_py
            .lines()
            .filter(|line| line.trim_start().starts_with("(\""))
            .count();
        assert_eq!(
            py_fields, FIELDS,
            "FIELDS enum in prefill_select.rs must match FIELDS list in prefill_select_build.py"
        );
    }
}

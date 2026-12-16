//! Block-max full-sequence sparse indexer scoring and candidate-block selection kernels.

use hlse::compute::{self, Arg, Grid, Value};
use hlse::kernel::{Kernel, Op, listed};
use hlse::tensor::{DType, Tensor};
use hlse::{Result, register};

use super::sources::{INDEX_SCORE_SM100, RADIX_TOPK_CUDA};
use crate::kernels::device_sms;
use crate::kernels::kv::{KvPlacement, SourceRows, page_stride};

/// The arguments of [`IndexScoreFullBlockMax`].
pub struct IndexScoreFullBlockMaxArgs<'a> {
    pub q_codes: &'a Tensor,
    pub q_scales: &'a Tensor,
    pub weights: &'a Tensor,
    pub src_plane: &'a Tensor,
    pub place: KvPlacement<'a>,
    pub source: SourceRows,
    pub q_offset: usize,
    pub q_count: usize,
    pub topk: usize,
    pub scale: f32,
    pub scores: &'a mut Tensor,
    pub blk_max: &'a mut Tensor,
}

/// Blackwell `sm_100a` 7-warp 4-stage 2D-TMA Level-1 indexer that emits both full scores and
/// 8-key `blk_max` summaries via warp-shuffle reduction for mathematically exact block-max
/// superset top-k.
pub struct IndexScoreFullBlockMax;

impl Op for IndexScoreFullBlockMax {
    const NAME: &'static str = "index_score_full_blkmax";
    type Args<'a> = IndexScoreFullBlockMaxArgs<'a>;

    fn arguments<'a>(a: &'a mut IndexScoreFullBlockMaxArgs<'_>) -> Vec<Arg<'a>> {
        let mut arguments = vec![
            Arg::Read(a.q_codes),
            Arg::Read(a.q_scales),
            Arg::Read(a.weights),
            Arg::Read(a.src_plane),
        ];
        arguments.extend(a.place.arguments());
        arguments.extend(a.source.arguments());
        arguments.extend([
            Arg::from(a.q_offset),
            Arg::from(a.q_count),
            Arg::from(a.topk),
            Arg::from(a.scale),
            Arg::Write(a.scores),
            Arg::Write(a.blk_max),
        ]);
        arguments
    }

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> Result<IndexScoreFullBlockMaxArgs<'a>> {
        let [
            q_codes,
            q_scales,
            weights,
            src_plane,
            tables,
            slots,
            positions,
            offsets,
            ratio,
            src_plane_id,
            entry_off,
            key_off,
            pool_kv_id,
            pool_sc_id,
            capacity,
            q_offset,
            q_count,
            topk,
            scale,
            scores,
            blk_max,
        ] = listed(Self::NAME, arguments)?;
        Ok(IndexScoreFullBlockMaxArgs {
            q_codes: q_codes.read()?,
            q_scales: q_scales.read()?,
            weights: weights.read()?,
            src_plane: src_plane.read()?,
            place: KvPlacement::from_arguments([tables, slots, positions, offsets])?,
            source: SourceRows::from_arguments([
                ratio,
                src_plane_id,
                entry_off,
                key_off,
                pool_kv_id,
                pool_sc_id,
                capacity,
            ])?,
            q_offset: q_offset.integer()?,
            q_count: q_count.integer()?,
            topk: topk.integer()?,
            scale: scale.float()?,
            scores: scores.write()?,
            blk_max: blk_max.write()?,
        })
    }
}

/// Decide whether `dsv41_index_score_full_blkmax_mc_sm100` should split `[q_offset, q_offset + q_count)`
/// into 4-token chunks instead of request-aligned groups.
///
/// Request-aligned groups avoid straggler chunks that straddle two requests (e.g., `K=5` speculative
/// verify with 6 tokens/request) and preserve full split-K parallelism whenever the active requests
/// can saturate the `2 * sms` wave at `max_splits = 64`. Few-request prefill chunks fall back to
/// 4-token chunked groups so they still saturate all SMs.
pub(crate) fn blkmax_use_chunked(
    requests: usize,
    tokens: usize,
    q_count: usize,
    sms: usize,
) -> bool {
    if tokens <= 4 * requests {
        return false;
    }
    let total_groups = requests.max(1);
    let active_groups = if q_count >= tokens {
        total_groups
    } else {
        total_groups
            .saturating_mul(q_count)
            .div_ceil(tokens.max(1))
            .clamp(1, total_groups)
    };
    let wave = (2 * sms).max(1);
    active_groups.saturating_mul(64) < wave
}

/// Compute `(splits, grid_blocks)` for `dsv41_index_score_full_blkmax_mc_sm100` targeting a
/// `2 * sms` wave (`2 CTAs/SM`).
pub(crate) fn blkmax_launch_grid(
    requests: usize,
    tokens: usize,
    q_count: usize,
    sms: usize,
) -> (usize, usize) {
    let wave = (2 * sms).max(1);
    if blkmax_use_chunked(requests, tokens, q_count, sms) {
        let active_groups = q_count.div_ceil(4).max(1);
        let splits = (wave / active_groups).clamp(1, 64);
        let grid_blocks = (active_groups * splits).clamp(1, wave);
        return (splits, grid_blocks);
    }

    let total_groups = requests.max(1);
    let active_groups = if q_count >= tokens {
        total_groups
    } else {
        total_groups
            .saturating_mul(q_count)
            .div_ceil(tokens.max(1))
            .clamp(1, total_groups)
    };
    let splits = (wave / active_groups).clamp(1, 64);
    let work_groups = if active_groups >= total_groups {
        total_groups
    } else {
        (active_groups + 2).min(total_groups)
    };
    let grid_blocks = (work_groups * splits).clamp(1, wave);
    (splits, grid_blocks)
}

fn launch_index_score_full_blkmax(a: IndexScoreFullBlockMaxShardedArgs<'_>) -> Result<()> {
    let IndexScoreFullBlockMaxShardedArgs {
        q_codes,
        q_scales,
        weights,
        src_plane,
        place,
        source,
        q_offset,
        q_count,
        q_in_base,
        topk,
        scale,
        scores,
        blk_max,
    } = a;
    if q_count == 0 {
        return Ok(());
    }
    let shape = q_codes.shape();
    let (heads, index) = (shape[1], shape[2]);
    let requests = place.offsets.len() - 1;
    let tokens = place.positions.len();
    let width = src_plane.width();
    let page_size = src_plane.shape()[1];
    let pitch = place.tables.width();
    let max_blocks = blk_max.width();

    let sms = device_sms()?;
    // 14-warp 2-CTAs/SM (`256` TMEM cols, `STAGES=3`, `69,632 B` SMEM, <= 64 regs, 0 spills,
    // `2 * sms` split-K parallelism) beats 22-warp 1-CTA/SM across all BS=1..64 (-37% at BS=64,
    // -36% at BS=32 on GB200).
    let cons_warps = 8usize;
    let chunked = blkmax_use_chunked(requests, tokens, q_count, sms);
    let (splits, grid_blocks) = blkmax_launch_grid(requests, tokens, q_count, sms);
    let total_pages = src_plane.len();
    let mut tmap_ws = Tensor::temporary(&[(grid_blocks + 1) * 128], DType::U8);
    let module = compute::module(
        INDEX_SCORE_SM100,
        &[
            ("kernel", Value::Text("index_score_full_blkmax_mc_sm100")),
            ("CONS_WARPS", Value::from(cons_warps)),
            ("RATIO", Value::from(source.ratio)),
            ("HEADS", Value::from(heads)),
            ("INDEX", Value::from(index)),
            ("TOPK", Value::from(topk)),
            ("PAGE", Value::from(page_size)),
        ],
    )?;
    let mut args = vec![
        Arg::Read(q_codes),
        Arg::Read(q_scales),
        Arg::Read(weights),
        Arg::Read(src_plane),
        Arg::Read(place.tables),
        Arg::Read(place.slots),
        Arg::Read(place.positions),
        Arg::Read(place.offsets),
        Arg::Write(scores),
        Arg::Write(blk_max),
        Arg::Write(&mut tmap_ws),
        Arg::from(total_pages),
        Arg::from(q_offset),
        Arg::from(q_count),
        Arg::from(q_in_base),
        Arg::from(requests),
        Arg::from(tokens),
        Arg::from(width),
        Arg::from(pitch),
        Arg::from(page_stride(src_plane)?),
        Arg::from(source.key_off),
        Arg::from(source.capacity),
        Arg::from(max_blocks),
        Arg::from(scale),
        Arg::from(splits),
        Arg::from(usize::from(chunked)),
    ];
    compute::launch(
        &module,
        Grid {
            blocks: [grid_blocks, 1, 1],
        },
        &mut args,
    )
}

struct IndexScoreFullBlockMaxKernel;

impl Kernel<IndexScoreFullBlockMax> for IndexScoreFullBlockMaxKernel {
    fn launch(&self, a: IndexScoreFullBlockMaxArgs<'_>) -> Result<()> {
        launch_index_score_full_blkmax(IndexScoreFullBlockMaxShardedArgs {
            q_codes: a.q_codes,
            q_scales: a.q_scales,
            weights: a.weights,
            src_plane: a.src_plane,
            place: a.place,
            source: a.source,
            q_offset: a.q_offset,
            q_count: a.q_count,
            q_in_base: 0,
            topk: a.topk,
            scale: a.scale,
            scores: a.scores,
            blk_max: a.blk_max,
        })
    }
}

/// The arguments of [`SelectTopkFullBlockMax`].
pub struct SelectTopkFullBlockMaxArgs<'a> {
    pub scores: &'a Tensor,
    pub blk_max: &'a Tensor,
    pub place: KvPlacement<'a>,
    pub source: SourceRows,
    pub q_offset: usize,
    pub q_count: usize,
    pub out: &'a mut Tensor,
}

/// Mathematically exact block-max superset top-k (`blkmax`): scans L2-resident 8-key `blk_max`,
/// selects the exact top-K blocks, then resolves exact top-K elements in SMEM (0 bit diffs).
pub struct SelectTopkFullBlockMax;

impl Op for SelectTopkFullBlockMax {
    const NAME: &'static str = "select_topk_full_blkmax";
    type Args<'a> = SelectTopkFullBlockMaxArgs<'a>;

    fn arguments<'a>(a: &'a mut SelectTopkFullBlockMaxArgs<'_>) -> Vec<Arg<'a>> {
        let mut arguments = vec![Arg::Read(a.scores), Arg::Read(a.blk_max)];
        arguments.extend(a.place.arguments());
        arguments.extend(a.source.arguments());
        arguments.extend([
            Arg::from(a.q_offset),
            Arg::from(a.q_count),
            Arg::Write(a.out),
        ]);
        arguments
    }

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> Result<SelectTopkFullBlockMaxArgs<'a>> {
        let [
            scores,
            blk_max,
            tables,
            slots,
            positions,
            offsets,
            ratio,
            src_plane_id,
            entry_off,
            key_off,
            pool_kv_id,
            pool_sc_id,
            capacity,
            q_offset,
            q_count,
            out,
        ] = listed(Self::NAME, arguments)?;
        Ok(SelectTopkFullBlockMaxArgs {
            scores: scores.read()?,
            blk_max: blk_max.read()?,
            place: KvPlacement::from_arguments([tables, slots, positions, offsets])?,
            source: SourceRows::from_arguments([
                ratio,
                src_plane_id,
                entry_off,
                key_off,
                pool_kv_id,
                pool_sc_id,
                capacity,
            ])?,
            q_offset: q_offset.integer()?,
            q_count: q_count.integer()?,
            out: out.write()?,
        })
    }
}

fn launch_select_topk_full_blkmax(a: SelectTopkFullBlockMaxShardedArgs<'_>) -> Result<()> {
    let SelectTopkFullBlockMaxShardedArgs {
        scores,
        blk_max,
        place,
        source,
        q_offset,
        out_offset,
        q_count,
        out,
    } = a;
    if q_count == 0 {
        return Ok(());
    }
    let topk = out.width();
    let max_blocks = blk_max.width();
    let module = compute::module(
        RADIX_TOPK_CUDA,
        &[
            ("KERNEL", Value::Text("dsv41_select_topk_full_blkmax")),
            ("RATIO", Value::from(source.ratio)),
            ("TOPK", Value::from(topk)),
        ],
    )?;
    let mut args = vec![
        Arg::Read(scores),
        Arg::Read(blk_max),
        Arg::Read(place.slots),
        Arg::Read(place.positions),
        Arg::Write(out),
        Arg::from(q_offset),
        Arg::from(out_offset),
        Arg::from(source.capacity),
        Arg::from(max_blocks),
    ];
    compute::launch(&module, Grid::linear(q_count), &mut args)
}

struct SelectTopkFullBlockMaxKernel;

impl Kernel<SelectTopkFullBlockMax> for SelectTopkFullBlockMaxKernel {
    fn launch(&self, a: SelectTopkFullBlockMaxArgs<'_>) -> Result<()> {
        launch_select_topk_full_blkmax(SelectTopkFullBlockMaxShardedArgs {
            scores: a.scores,
            blk_max: a.blk_max,
            place: a.place,
            source: a.source,
            q_offset: a.q_offset,
            out_offset: a.q_offset,
            q_count: a.q_count,
            out: a.out,
        })
    }
}

/// The arguments of [`SelectCandidateBlocksBlockMax`].
pub struct SelectCandidateBlocksBlockMaxArgs<'a> {
    pub blk_max: &'a Tensor,
    pub place: KvPlacement<'a>,
    pub source: SourceRows,
    pub q_offset: usize,
    pub q_count: usize,
    pub block_size: usize,
    pub out: &'a mut Tensor,
}

/// Level-1 candidate block selection reading ONLY pre-emitted 8-key `blk_max` (zero reads of
/// 128K `scores`, 4 CTAs/SM, zero spills, bit-exact with [`SelectCandidateBlocks`]).
pub struct SelectCandidateBlocksBlockMax;

impl Op for SelectCandidateBlocksBlockMax {
    const NAME: &'static str = "select_candidate_blocks_blkmax";
    type Args<'a> = SelectCandidateBlocksBlockMaxArgs<'a>;

    fn arguments<'a>(a: &'a mut SelectCandidateBlocksBlockMaxArgs<'_>) -> Vec<Arg<'a>> {
        let mut arguments = vec![Arg::Read(a.blk_max)];
        arguments.extend(a.place.arguments());
        arguments.extend(a.source.arguments());
        arguments.extend([
            Arg::from(a.q_offset),
            Arg::from(a.q_count),
            Arg::from(a.block_size),
            Arg::Write(a.out),
        ]);
        arguments
    }

    fn from_arguments<'a>(
        arguments: Vec<Arg<'a>>,
    ) -> Result<SelectCandidateBlocksBlockMaxArgs<'a>> {
        let [
            blk_max,
            tables,
            slots,
            positions,
            offsets,
            ratio,
            src_plane_id,
            entry_off,
            key_off,
            pool_kv_id,
            pool_sc_id,
            capacity,
            q_offset,
            q_count,
            block_size,
            out,
        ] = listed(Self::NAME, arguments)?;
        Ok(SelectCandidateBlocksBlockMaxArgs {
            blk_max: blk_max.read()?,
            place: KvPlacement::from_arguments([tables, slots, positions, offsets])?,
            source: SourceRows::from_arguments([
                ratio,
                src_plane_id,
                entry_off,
                key_off,
                pool_kv_id,
                pool_sc_id,
                capacity,
            ])?,
            q_offset: q_offset.integer()?,
            q_count: q_count.integer()?,
            block_size: block_size.integer()?,
            out: out.write()?,
        })
    }
}

fn launch_select_candidate_blocks_blkmax(
    a: SelectCandidateBlocksBlockMaxShardedArgs<'_>,
) -> Result<()> {
    let SelectCandidateBlocksBlockMaxShardedArgs {
        blk_max,
        place,
        source,
        q_offset,
        out_offset,
        q_count,
        block_size,
        out,
    } = a;
    if q_count == 0 {
        return Ok(());
    }
    let topk_blocks = out.width();
    let max_blocks = blk_max.width();
    let module = compute::module(
        RADIX_TOPK_CUDA,
        &[
            (
                "KERNEL",
                Value::Text("dsv41_select_candidate_blocks_blkmax"),
            ),
            ("RATIO", Value::from(source.ratio)),
            ("CBLOCK", Value::from(block_size)),
            ("TOPK_BLOCKS", Value::from(topk_blocks)),
        ],
    )?;
    let mut args = vec![
        Arg::Read(blk_max),
        Arg::Read(place.slots),
        Arg::Read(place.positions),
        Arg::Write(out),
        Arg::from(q_offset),
        Arg::from(out_offset),
        Arg::from(source.capacity),
        Arg::from(max_blocks),
    ];
    compute::launch(&module, Grid::linear(q_count), &mut args)
}

struct SelectCandidateBlocksBlockMaxKernel;

impl Kernel<SelectCandidateBlocksBlockMax> for SelectCandidateBlocksBlockMaxKernel {
    fn launch(&self, a: SelectCandidateBlocksBlockMaxArgs<'_>) -> Result<()> {
        launch_select_candidate_blocks_blkmax(SelectCandidateBlocksBlockMaxShardedArgs {
            blk_max: a.blk_max,
            place: a.place,
            source: a.source,
            q_offset: a.q_offset,
            out_offset: a.q_offset,
            q_count: a.q_count,
            block_size: a.block_size,
            out: a.out,
        })
    }
}

/// The arguments of [`IndexScoreFullBlockMaxSharded`].
pub struct IndexScoreFullBlockMaxShardedArgs<'a> {
    pub q_codes: &'a Tensor,
    pub q_scales: &'a Tensor,
    pub weights: &'a Tensor,
    pub src_plane: &'a Tensor,
    pub place: KvPlacement<'a>,
    pub source: SourceRows,
    pub q_offset: usize,
    pub q_count: usize,
    pub q_in_base: usize,
    pub topk: usize,
    pub scale: f32,
    pub scores: &'a mut Tensor,
    pub blk_max: &'a mut Tensor,
}

/// TP-sharded Level-1 `blkmax` indexer scoring over shard-local `(q_codes, q_scales, weights)`
/// starting at global token `q_in_base`.
pub struct IndexScoreFullBlockMaxSharded;

impl Op for IndexScoreFullBlockMaxSharded {
    const NAME: &'static str = "index_score_full_blkmax_sharded";
    type Args<'a> = IndexScoreFullBlockMaxShardedArgs<'a>;

    fn arguments<'a>(a: &'a mut IndexScoreFullBlockMaxShardedArgs<'_>) -> Vec<Arg<'a>> {
        let mut arguments = vec![
            Arg::Read(a.q_codes),
            Arg::Read(a.q_scales),
            Arg::Read(a.weights),
            Arg::Read(a.src_plane),
        ];
        arguments.extend(a.place.arguments());
        arguments.extend(a.source.arguments());
        arguments.extend([
            Arg::from(a.q_offset),
            Arg::from(a.q_count),
            Arg::from(a.q_in_base),
            Arg::from(a.topk),
            Arg::from(a.scale),
            Arg::Write(a.scores),
            Arg::Write(a.blk_max),
        ]);
        arguments
    }

    fn from_arguments<'a>(
        arguments: Vec<Arg<'a>>,
    ) -> Result<IndexScoreFullBlockMaxShardedArgs<'a>> {
        let [
            q_codes,
            q_scales,
            weights,
            src_plane,
            tables,
            slots,
            positions,
            offsets,
            ratio,
            src_plane_id,
            entry_off,
            key_off,
            pool_kv_id,
            pool_sc_id,
            capacity,
            q_offset,
            q_count,
            q_in_base,
            topk,
            scale,
            scores,
            blk_max,
        ] = listed(Self::NAME, arguments)?;
        Ok(IndexScoreFullBlockMaxShardedArgs {
            q_codes: q_codes.read()?,
            q_scales: q_scales.read()?,
            weights: weights.read()?,
            src_plane: src_plane.read()?,
            place: KvPlacement::from_arguments([tables, slots, positions, offsets])?,
            source: SourceRows::from_arguments([
                ratio,
                src_plane_id,
                entry_off,
                key_off,
                pool_kv_id,
                pool_sc_id,
                capacity,
            ])?,
            q_offset: q_offset.integer()?,
            q_count: q_count.integer()?,
            q_in_base: q_in_base.integer()?,
            topk: topk.integer()?,
            scale: scale.float()?,
            scores: scores.write()?,
            blk_max: blk_max.write()?,
        })
    }
}

struct IndexScoreFullBlockMaxShardedKernel;

impl Kernel<IndexScoreFullBlockMaxSharded> for IndexScoreFullBlockMaxShardedKernel {
    fn launch(&self, a: IndexScoreFullBlockMaxShardedArgs<'_>) -> Result<()> {
        launch_index_score_full_blkmax(a)
    }
}

/// The arguments of [`SelectTopkFullBlockMaxSharded`].
pub struct SelectTopkFullBlockMaxShardedArgs<'a> {
    pub scores: &'a Tensor,
    pub blk_max: &'a Tensor,
    pub place: KvPlacement<'a>,
    pub source: SourceRows,
    pub q_offset: usize,
    pub out_offset: usize,
    pub q_count: usize,
    pub out: &'a mut Tensor,
}

/// TP-sharded Level-1 `blkmax` exact top-k writing to shard-local `out[out_offset ..]`.
pub struct SelectTopkFullBlockMaxSharded;

impl Op for SelectTopkFullBlockMaxSharded {
    const NAME: &'static str = "select_topk_full_blkmax_sharded";
    type Args<'a> = SelectTopkFullBlockMaxShardedArgs<'a>;

    fn arguments<'a>(a: &'a mut SelectTopkFullBlockMaxShardedArgs<'_>) -> Vec<Arg<'a>> {
        let mut arguments = vec![Arg::Read(a.scores), Arg::Read(a.blk_max)];
        arguments.extend(a.place.arguments());
        arguments.extend(a.source.arguments());
        arguments.extend([
            Arg::from(a.q_offset),
            Arg::from(a.out_offset),
            Arg::from(a.q_count),
            Arg::Write(a.out),
        ]);
        arguments
    }

    fn from_arguments<'a>(
        arguments: Vec<Arg<'a>>,
    ) -> Result<SelectTopkFullBlockMaxShardedArgs<'a>> {
        let [
            scores,
            blk_max,
            tables,
            slots,
            positions,
            offsets,
            ratio,
            src_plane_id,
            entry_off,
            key_off,
            pool_kv_id,
            pool_sc_id,
            capacity,
            q_offset,
            out_offset,
            q_count,
            out,
        ] = listed(Self::NAME, arguments)?;
        Ok(SelectTopkFullBlockMaxShardedArgs {
            scores: scores.read()?,
            blk_max: blk_max.read()?,
            place: KvPlacement::from_arguments([tables, slots, positions, offsets])?,
            source: SourceRows::from_arguments([
                ratio,
                src_plane_id,
                entry_off,
                key_off,
                pool_kv_id,
                pool_sc_id,
                capacity,
            ])?,
            q_offset: q_offset.integer()?,
            out_offset: out_offset.integer()?,
            q_count: q_count.integer()?,
            out: out.write()?,
        })
    }
}

struct SelectTopkFullBlockMaxShardedKernel;

impl Kernel<SelectTopkFullBlockMaxSharded> for SelectTopkFullBlockMaxShardedKernel {
    fn launch(&self, a: SelectTopkFullBlockMaxShardedArgs<'_>) -> Result<()> {
        launch_select_topk_full_blkmax(a)
    }
}

/// The arguments of [`SelectCandidateBlocksBlockMaxSharded`].
pub struct SelectCandidateBlocksBlockMaxShardedArgs<'a> {
    pub blk_max: &'a Tensor,
    pub place: KvPlacement<'a>,
    pub source: SourceRows,
    pub q_offset: usize,
    pub out_offset: usize,
    pub q_count: usize,
    pub block_size: usize,
    pub out: &'a mut Tensor,
}

/// TP-sharded Level-1 `blkmax` candidate-block selection writing to shard-local `out[out_offset ..]`.
pub struct SelectCandidateBlocksBlockMaxSharded;

impl Op for SelectCandidateBlocksBlockMaxSharded {
    const NAME: &'static str = "select_candidate_blocks_blkmax_sharded";
    type Args<'a> = SelectCandidateBlocksBlockMaxShardedArgs<'a>;

    fn arguments<'a>(a: &'a mut SelectCandidateBlocksBlockMaxShardedArgs<'_>) -> Vec<Arg<'a>> {
        let mut arguments = vec![Arg::Read(a.blk_max)];
        arguments.extend(a.place.arguments());
        arguments.extend(a.source.arguments());
        arguments.extend([
            Arg::from(a.q_offset),
            Arg::from(a.out_offset),
            Arg::from(a.q_count),
            Arg::from(a.block_size),
            Arg::Write(a.out),
        ]);
        arguments
    }

    fn from_arguments<'a>(
        arguments: Vec<Arg<'a>>,
    ) -> Result<SelectCandidateBlocksBlockMaxShardedArgs<'a>> {
        let [
            blk_max,
            tables,
            slots,
            positions,
            offsets,
            ratio,
            src_plane_id,
            entry_off,
            key_off,
            pool_kv_id,
            pool_sc_id,
            capacity,
            q_offset,
            out_offset,
            q_count,
            block_size,
            out,
        ] = listed(Self::NAME, arguments)?;
        Ok(SelectCandidateBlocksBlockMaxShardedArgs {
            blk_max: blk_max.read()?,
            place: KvPlacement::from_arguments([tables, slots, positions, offsets])?,
            source: SourceRows::from_arguments([
                ratio,
                src_plane_id,
                entry_off,
                key_off,
                pool_kv_id,
                pool_sc_id,
                capacity,
            ])?,
            q_offset: q_offset.integer()?,
            out_offset: out_offset.integer()?,
            q_count: q_count.integer()?,
            block_size: block_size.integer()?,
            out: out.write()?,
        })
    }
}

struct SelectCandidateBlocksBlockMaxShardedKernel;

impl Kernel<SelectCandidateBlocksBlockMaxSharded> for SelectCandidateBlocksBlockMaxShardedKernel {
    fn launch(&self, a: SelectCandidateBlocksBlockMaxShardedArgs<'_>) -> Result<()> {
        launch_select_candidate_blocks_blkmax(a)
    }
}

pub(super) fn register() {
    register::kernel::<IndexScoreFullBlockMax>("", IndexScoreFullBlockMaxKernel);
    register::kernel::<SelectTopkFullBlockMax>("", SelectTopkFullBlockMaxKernel);
    register::kernel::<SelectCandidateBlocksBlockMax>("", SelectCandidateBlocksBlockMaxKernel);
    register::kernel::<IndexScoreFullBlockMaxSharded>("", IndexScoreFullBlockMaxShardedKernel);
    register::kernel::<SelectTopkFullBlockMaxSharded>("", SelectTopkFullBlockMaxShardedKernel);
    register::kernel::<SelectCandidateBlocksBlockMaxSharded>(
        "",
        SelectCandidateBlocksBlockMaxShardedKernel,
    );
}

#[cfg(test)]
mod tests {
    use super::blkmax_launch_grid;

    #[test]
    fn blkmax_grid_preserves_decode_and_saturates_prefill() {
        let sms = 148;
        // Decode / 4-token verify (`tokens <= 4 * requests`): exact match with prior schedule.
        // c64 verify on TP4 (`requests=64, tokens=256, q_count=64`): active_groups=16, splits=18.
        assert_eq!(blkmax_launch_grid(64, 256, 64, sms), (18, 296));
        // c1 verify unsharded (`requests=1, tokens=4, q_count=4`): active_groups=1, splits=64.
        assert_eq!(blkmax_launch_grid(1, 4, 4, sms), (64, 64));
        // Plain decode or prefill CUDA graph bucket with `requests == tokens`: always uses
        // `requests` request-aligned groups (`offsets_ptr`) rather than assuming 1 token/request.
        assert_eq!(blkmax_launch_grid(32, 32, 32, sms), (9, 288));
        assert_eq!(blkmax_launch_grid(128, 128, 128, sms), (2, 256));
        assert_eq!(blkmax_launch_grid(256, 256, 256, sms), (1, 256));

        // Prefill (`tokens > 4 * requests`): uses `q_count.div_ceil(4)` chunked 4-token groups.
        // 4K prefill on TP4 at 128K (`q_chunk=512`, `requests=4`): active_groups=128, splits=2, 256 CTAs.
        assert_eq!(blkmax_launch_grid(4, 4096, 512, sms), (2, 256));
        // 4K prefill on TP4 at 4K (`q_count=1024`, `requests=1`): active_groups=256, splits=1, 256 CTAs.
        assert_eq!(blkmax_launch_grid(1, 4096, 1024, sms), (1, 256));
        // 512-token prefill on TP4 (`q_count=128`, `requests=1`): active_groups=32, splits=9, 288 CTAs.
        assert_eq!(blkmax_launch_grid(1, 512, 128, sms), (9, 288));
        // Tiny 64-token single-request prefill: active_groups=16, splits=18, 288 CTAs.
        assert_eq!(blkmax_launch_grid(1, 64, 64, sms), (18, 288));

        // K=5 speculative verify (`6` tokens/req): request-aligned when requests saturate the wave,
        // avoiding cross-request straggler chunks and raising split-K parallelism by 1.5x.
        assert_eq!(blkmax_launch_grid(16, 96, 96, sms), (18, 288));
        assert_eq!(blkmax_launch_grid(32, 192, 192, sms), (9, 288));
        assert_eq!(blkmax_launch_grid(48, 288, 288, sms), (6, 288));
        // Single-request K=5 still chunks to saturate beyond 64 splits.
        assert_eq!(blkmax_launch_grid(1, 6, 6, sms), (64, 128));
    }
}

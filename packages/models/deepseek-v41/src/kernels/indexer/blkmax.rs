//! Block-max full-sequence sparse indexer scoring and candidate-block selection kernels.

use evoserve::compute::{self, Arg, Grid, Value};
use evoserve::kernel::{Kernel, Op, listed};
use evoserve::tensor::{DType, Tensor};
use evoserve::{Result, register};

use super::sources::{INDEX_SCORE_SM100, RADIX_TOPK_CUDA};
use crate::kernels::device_sms;
use crate::kernels::kv::{Place, SourceRows, page_stride};

/// The arguments of [`IndexScoreFullBlkmax`].
pub struct IndexScoreFullBlkmaxArgs<'a> {
    pub q_codes: &'a Tensor,
    pub q_scales: &'a Tensor,
    pub weights: &'a Tensor,
    pub src_plane: &'a Tensor,
    pub place: Place<'a>,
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
pub struct IndexScoreFullBlkmax;

impl Op for IndexScoreFullBlkmax {
    const NAME: &'static str = "index_score_full_blkmax";
    type Args<'a> = IndexScoreFullBlkmaxArgs<'a>;

    fn arguments<'a>(a: &'a mut IndexScoreFullBlkmaxArgs<'_>) -> Vec<Arg<'a>> {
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

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> Result<IndexScoreFullBlkmaxArgs<'a>> {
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
        Ok(IndexScoreFullBlkmaxArgs {
            q_codes: q_codes.read()?,
            q_scales: q_scales.read()?,
            weights: weights.read()?,
            src_plane: src_plane.read()?,
            place: Place::from_arguments([tables, slots, positions, offsets])?,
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

#[allow(clippy::too_many_arguments)]
fn launch_index_score_full_blkmax(
    q_codes: &Tensor,
    q_scales: &Tensor,
    weights: &Tensor,
    src_plane: &Tensor,
    place: Place<'_>,
    source: SourceRows,
    q_offset: usize,
    q_count: usize,
    q_in_base: usize,
    topk: usize,
    scale: f32,
    scores: &mut Tensor,
    blk_max: &mut Tensor,
) -> Result<()> {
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
    let per_token = requests == tokens;
    let total_groups = if per_token {
        requests.div_ceil(4)
    } else {
        requests
    }
    .max(1);
    let active_groups = if q_count >= tokens {
        total_groups
    } else {
        total_groups
            .saturating_mul(q_count)
            .div_ceil(tokens.max(1))
            .clamp(1, total_groups)
    };
    // 14-warp 2-CTAs/SM (`256` TMEM cols, `STAGES=3`, `69,632 B` SMEM, <= 64 regs, 0 spills,
    // `2 * sms` split-K parallelism) beats 22-warp 1-CTA/SM across all BS=1..64 (-37% at BS=64,
    // -36% at BS=32 on GB200).
    let cons_warps = 8usize;
    let wave = 2 * sms;
    let splits = (wave / active_groups).clamp(1, wave);
    let work_groups = if q_count >= tokens {
        total_groups
    } else {
        (active_groups + 2).min(total_groups)
    };
    let grid_blocks = (work_groups * splits).clamp(1, wave);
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
    ];
    compute::launch(
        &module,
        Grid {
            blocks: [grid_blocks, 1, 1],
        },
        &mut args,
    )
}

struct IndexScoreFullBlkmaxKernel;

impl Kernel<IndexScoreFullBlkmax> for IndexScoreFullBlkmaxKernel {
    fn launch(&self, a: IndexScoreFullBlkmaxArgs<'_>) -> Result<()> {
        launch_index_score_full_blkmax(
            a.q_codes,
            a.q_scales,
            a.weights,
            a.src_plane,
            a.place,
            a.source,
            a.q_offset,
            a.q_count,
            0,
            a.topk,
            a.scale,
            a.scores,
            a.blk_max,
        )
    }
}

/// The arguments of [`SelectTopkFullBlkmax`].
pub struct SelectTopkFullBlkmaxArgs<'a> {
    pub scores: &'a Tensor,
    pub blk_max: &'a Tensor,
    pub place: Place<'a>,
    pub source: SourceRows,
    pub q_offset: usize,
    pub q_count: usize,
    pub out: &'a mut Tensor,
}

/// Mathematically exact block-max superset top-k (`blkmax`): scans L2-resident 8-key `blk_max`,
/// selects the exact top-K blocks, then resolves exact top-K elements in SMEM (0 bit diffs).
pub struct SelectTopkFullBlkmax;

impl Op for SelectTopkFullBlkmax {
    const NAME: &'static str = "select_topk_full_blkmax";
    type Args<'a> = SelectTopkFullBlkmaxArgs<'a>;

    fn arguments<'a>(a: &'a mut SelectTopkFullBlkmaxArgs<'_>) -> Vec<Arg<'a>> {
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

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> Result<SelectTopkFullBlkmaxArgs<'a>> {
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
        Ok(SelectTopkFullBlkmaxArgs {
            scores: scores.read()?,
            blk_max: blk_max.read()?,
            place: Place::from_arguments([tables, slots, positions, offsets])?,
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

#[allow(clippy::too_many_arguments)]
fn launch_select_topk_full_blkmax(
    scores: &Tensor,
    blk_max: &Tensor,
    place: Place<'_>,
    source: SourceRows,
    q_offset: usize,
    out_offset: usize,
    q_count: usize,
    out: &mut Tensor,
) -> Result<()> {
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

struct SelectTopkFullBlkmaxKernel;

impl Kernel<SelectTopkFullBlkmax> for SelectTopkFullBlkmaxKernel {
    fn launch(&self, a: SelectTopkFullBlkmaxArgs<'_>) -> Result<()> {
        launch_select_topk_full_blkmax(
            a.scores, a.blk_max, a.place, a.source, a.q_offset, a.q_offset, a.q_count, a.out,
        )
    }
}

/// The arguments of [`SelectCandidateBlocksBlkmax`].
pub struct SelectCandidateBlocksBlkmaxArgs<'a> {
    pub blk_max: &'a Tensor,
    pub place: Place<'a>,
    pub source: SourceRows,
    pub q_offset: usize,
    pub q_count: usize,
    pub block_size: usize,
    pub out: &'a mut Tensor,
}

/// Level-1 candidate block selection reading ONLY pre-emitted 8-key `blk_max` (zero reads of
/// 128K `scores`, 4 CTAs/SM, zero spills, bit-exact with [`SelectCandidateBlocks`]).
pub struct SelectCandidateBlocksBlkmax;

impl Op for SelectCandidateBlocksBlkmax {
    const NAME: &'static str = "select_candidate_blocks_blkmax";
    type Args<'a> = SelectCandidateBlocksBlkmaxArgs<'a>;

    fn arguments<'a>(a: &'a mut SelectCandidateBlocksBlkmaxArgs<'_>) -> Vec<Arg<'a>> {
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

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> Result<SelectCandidateBlocksBlkmaxArgs<'a>> {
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
        Ok(SelectCandidateBlocksBlkmaxArgs {
            blk_max: blk_max.read()?,
            place: Place::from_arguments([tables, slots, positions, offsets])?,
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

#[allow(clippy::too_many_arguments)]
fn launch_select_candidate_blocks_blkmax(
    blk_max: &Tensor,
    place: Place<'_>,
    source: SourceRows,
    q_offset: usize,
    out_offset: usize,
    q_count: usize,
    block_size: usize,
    out: &mut Tensor,
) -> Result<()> {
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

struct SelectCandidateBlocksBlkmaxKernel;

impl Kernel<SelectCandidateBlocksBlkmax> for SelectCandidateBlocksBlkmaxKernel {
    fn launch(&self, a: SelectCandidateBlocksBlkmaxArgs<'_>) -> Result<()> {
        launch_select_candidate_blocks_blkmax(
            a.blk_max,
            a.place,
            a.source,
            a.q_offset,
            a.q_offset,
            a.q_count,
            a.block_size,
            a.out,
        )
    }
}

/// The arguments of [`IndexScoreFullBlkmaxSharded`].
pub struct IndexScoreFullBlkmaxShardedArgs<'a> {
    pub q_codes: &'a Tensor,
    pub q_scales: &'a Tensor,
    pub weights: &'a Tensor,
    pub src_plane: &'a Tensor,
    pub place: Place<'a>,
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
pub struct IndexScoreFullBlkmaxSharded;

impl Op for IndexScoreFullBlkmaxSharded {
    const NAME: &'static str = "index_score_full_blkmax_sharded";
    type Args<'a> = IndexScoreFullBlkmaxShardedArgs<'a>;

    fn arguments<'a>(a: &'a mut IndexScoreFullBlkmaxShardedArgs<'_>) -> Vec<Arg<'a>> {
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

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> Result<IndexScoreFullBlkmaxShardedArgs<'a>> {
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
        Ok(IndexScoreFullBlkmaxShardedArgs {
            q_codes: q_codes.read()?,
            q_scales: q_scales.read()?,
            weights: weights.read()?,
            src_plane: src_plane.read()?,
            place: Place::from_arguments([tables, slots, positions, offsets])?,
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

struct IndexScoreFullBlkmaxShardedKernel;

impl Kernel<IndexScoreFullBlkmaxSharded> for IndexScoreFullBlkmaxShardedKernel {
    fn launch(&self, a: IndexScoreFullBlkmaxShardedArgs<'_>) -> Result<()> {
        launch_index_score_full_blkmax(
            a.q_codes,
            a.q_scales,
            a.weights,
            a.src_plane,
            a.place,
            a.source,
            a.q_offset,
            a.q_count,
            a.q_in_base,
            a.topk,
            a.scale,
            a.scores,
            a.blk_max,
        )
    }
}

/// The arguments of [`SelectTopkFullBlkmaxSharded`].
pub struct SelectTopkFullBlkmaxShardedArgs<'a> {
    pub scores: &'a Tensor,
    pub blk_max: &'a Tensor,
    pub place: Place<'a>,
    pub source: SourceRows,
    pub q_offset: usize,
    pub out_offset: usize,
    pub q_count: usize,
    pub out: &'a mut Tensor,
}

/// TP-sharded Level-1 `blkmax` exact top-k writing to shard-local `out[out_offset ..]`.
pub struct SelectTopkFullBlkmaxSharded;

impl Op for SelectTopkFullBlkmaxSharded {
    const NAME: &'static str = "select_topk_full_blkmax_sharded";
    type Args<'a> = SelectTopkFullBlkmaxShardedArgs<'a>;

    fn arguments<'a>(a: &'a mut SelectTopkFullBlkmaxShardedArgs<'_>) -> Vec<Arg<'a>> {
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

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> Result<SelectTopkFullBlkmaxShardedArgs<'a>> {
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
        Ok(SelectTopkFullBlkmaxShardedArgs {
            scores: scores.read()?,
            blk_max: blk_max.read()?,
            place: Place::from_arguments([tables, slots, positions, offsets])?,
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

struct SelectTopkFullBlkmaxShardedKernel;

impl Kernel<SelectTopkFullBlkmaxSharded> for SelectTopkFullBlkmaxShardedKernel {
    fn launch(&self, a: SelectTopkFullBlkmaxShardedArgs<'_>) -> Result<()> {
        launch_select_topk_full_blkmax(
            a.scores,
            a.blk_max,
            a.place,
            a.source,
            a.q_offset,
            a.out_offset,
            a.q_count,
            a.out,
        )
    }
}

/// The arguments of [`SelectCandidateBlocksBlkmaxSharded`].
pub struct SelectCandidateBlocksBlkmaxShardedArgs<'a> {
    pub blk_max: &'a Tensor,
    pub place: Place<'a>,
    pub source: SourceRows,
    pub q_offset: usize,
    pub out_offset: usize,
    pub q_count: usize,
    pub block_size: usize,
    pub out: &'a mut Tensor,
}

/// TP-sharded Level-1 `blkmax` candidate-block selection writing to shard-local `out[out_offset ..]`.
pub struct SelectCandidateBlocksBlkmaxSharded;

impl Op for SelectCandidateBlocksBlkmaxSharded {
    const NAME: &'static str = "select_candidate_blocks_blkmax_sharded";
    type Args<'a> = SelectCandidateBlocksBlkmaxShardedArgs<'a>;

    fn arguments<'a>(a: &'a mut SelectCandidateBlocksBlkmaxShardedArgs<'_>) -> Vec<Arg<'a>> {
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
    ) -> Result<SelectCandidateBlocksBlkmaxShardedArgs<'a>> {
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
        Ok(SelectCandidateBlocksBlkmaxShardedArgs {
            blk_max: blk_max.read()?,
            place: Place::from_arguments([tables, slots, positions, offsets])?,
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

struct SelectCandidateBlocksBlkmaxShardedKernel;

impl Kernel<SelectCandidateBlocksBlkmaxSharded> for SelectCandidateBlocksBlkmaxShardedKernel {
    fn launch(&self, a: SelectCandidateBlocksBlkmaxShardedArgs<'_>) -> Result<()> {
        launch_select_candidate_blocks_blkmax(
            a.blk_max,
            a.place,
            a.source,
            a.q_offset,
            a.out_offset,
            a.q_count,
            a.block_size,
            a.out,
        )
    }
}

pub(super) fn register() {
    register::kernel::<IndexScoreFullBlkmax>("", IndexScoreFullBlkmaxKernel);
    register::kernel::<SelectTopkFullBlkmax>("", SelectTopkFullBlkmaxKernel);
    register::kernel::<SelectCandidateBlocksBlkmax>("", SelectCandidateBlocksBlkmaxKernel);
    register::kernel::<IndexScoreFullBlkmaxSharded>("", IndexScoreFullBlkmaxShardedKernel);
    register::kernel::<SelectTopkFullBlkmaxSharded>("", SelectTopkFullBlkmaxShardedKernel);
    register::kernel::<SelectCandidateBlocksBlkmaxSharded>(
        "",
        SelectCandidateBlocksBlkmaxShardedKernel,
    );
}

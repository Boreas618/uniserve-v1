//! Two-level 128K sparse indexer scoring and exact radix / block-max top-k selection kernels.

use evoserve::compute::{self, Arg, Grid, Source, Value};
use evoserve::kernel::{Kernel, Op, listed};
use evoserve::tensor::{DType, Tensor};
use evoserve::{Result, register};

use super::kv::{Place, SourceRows, page_stride};
use super::{Param, device_sms, is_sm100, launch, warps};

/// Blackwell `sm_100a` CUDA C++ 128K radix top-k kernels (`Source::Cuda`).
const RADIX_TOPK_CUDA: Source = Source::Cuda {
    files: &[
        evoserve::kernel_file!("radix_topk.cu", "radix_topk.cu"),
        evoserve::kernel_file!("radix_topk_build.py", "radix_topk_build.py"),
    ],
    module: "radix_topk_build",
};

/// Self-authored Blackwell `sm_100a` CUDA C++ / `tcgen05` MXFP4 Indexer cubins.
const INDEX_SCORE_SM100: Source = Source::Cuda {
    files: &[
        evoserve::kernel_file!("index_score_sm100_build.py", "index_score_sm100_build.py"),
        evoserve::kernel_file!("index_score_sm100.cu", "index_score_sm100.cu"),
    ],
    module: "index_score_sm100_build",
};

/// The arguments of [`IndexScoreFull`].
pub struct IndexScoreFullArgs<'a> {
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
}

/// Scores visible packed MXFP4 index keys using native Blackwell MXFP4×MXFP8 `dot_scaled`.
pub struct IndexScoreFull;

impl Op for IndexScoreFull {
    const NAME: &'static str = "index_score_full";
    type Args<'a> = IndexScoreFullArgs<'a>;

    fn arguments<'a>(a: &'a mut IndexScoreFullArgs<'_>) -> Vec<Arg<'a>> {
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
        ]);
        arguments
    }

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> Result<IndexScoreFullArgs<'a>> {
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
        ] = listed(Self::NAME, arguments)?;
        Ok(IndexScoreFullArgs {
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
        })
    }
}

struct IndexScoreFullKernel;

impl Kernel<IndexScoreFull> for IndexScoreFullKernel {
    fn launch(&self, a: IndexScoreFullArgs<'_>) -> Result<()> {
        if a.q_count == 0 {
            return Ok(());
        }
        let shape = a.q_codes.shape();
        let (heads, index) = (shape[1], shape[2]);
        let requests = a.place.offsets.len() - 1;
        let tokens = a.place.positions.len();
        let width = a.src_plane.width();
        let page_size = a.src_plane.shape()[1];
        let pitch = a.place.tables.width();

        let sms = device_sms()?;
        let wave = 2 * sms;

        // Dispatch Blackwell `sm_100a` persistent 7-warp STAGES=4 hardware 2D-TMA
        // (`16U4_ALIGN16B`, `SWIZZLE_128B`, `L2_EVICT_LAST`) `tcgen05` Level-1 indexer across
        // decode, verify, mixed, and prefill chunks (packing up to 4 same-request tokens =
        // `4 x 32 = 128` heads per CTA).
        if is_sm100()?
            && heads == 32
            && index == 128
            && page_size == 64
            && matches!(a.source.ratio, 1 | 2)
            && (a.source.key_off * 2).is_multiple_of(16)
            && (width * 2).is_multiple_of(16)
        {
            let chunked_groups = tokens > 4 * requests || a.q_count < tokens;
            let num_groups = if chunked_groups {
                a.q_count.div_ceil(4)
            } else if requests == tokens {
                requests.div_ceil(4)
            } else {
                requests
            }
            .max(1);
            let splits = (wave / num_groups).clamp(1, wave);
            let grid_blocks = (num_groups * splits).clamp(1, wave);
            let total_pages = a.src_plane.len();
            let mut tmap_ws = Tensor::temporary(&[(grid_blocks + 1) * 128], DType::U8);
            let module = compute::module(
                INDEX_SCORE_SM100,
                &[
                    ("kernel", Value::Text("index_score_full_sm100")),
                    ("RATIO", Value::from(a.source.ratio)),
                    ("HEADS", Value::from(heads)),
                    ("INDEX", Value::from(index)),
                    ("TOPK", Value::from(a.topk)),
                    ("PAGE", Value::from(page_size)),
                ],
            )?;
            let mut args = vec![
                Arg::Read(a.q_codes),
                Arg::Read(a.q_scales),
                Arg::Read(a.weights),
                Arg::Read(a.src_plane),
                Arg::Read(a.place.tables),
                Arg::Read(a.place.slots),
                Arg::Read(a.place.positions),
                Arg::Read(a.place.offsets),
                Arg::Write(a.scores),
                Arg::Write(&mut tmap_ws),
                Arg::from(total_pages),
                Arg::from(a.q_offset),
                Arg::from(a.q_count),
                Arg::from(requests),
                Arg::from(tokens),
                Arg::from(width),
                Arg::from(pitch),
                Arg::from(page_stride(a.src_plane)?),
                Arg::from(a.source.key_off),
                Arg::from(a.source.capacity),
                Arg::from(a.scale),
                Arg::from(splits),
            ];
            return compute::launch(
                &module,
                Grid {
                    blocks: [grid_blocks, 1, 1],
                },
                &mut args,
            );
        }

        let [page, lanes] = a.place.constants(a.src_plane);
        let sizes = a.place.sizes(a.src_plane)?;
        let splits = (wave / a.q_count.max(1)).clamp(1, 32);

        let mut params = vec![
            Param::Read("q_codes_ptr", a.q_codes),
            Param::Read("q_scales_ptr", a.q_scales),
            Param::Read("w_ptr", a.weights),
            Param::Read("src_plane_ptr", a.src_plane),
        ];
        params.extend(a.place.params());
        params.push(Param::Write("scores_ptr", a.scores));
        params.push(Param::Int("q_offset", a.q_offset));
        params.extend(sizes);
        params.extend([
            Param::Int("key", a.source.key_off),
            Param::Int("capacity", a.source.capacity),
            Param::Float("scale", a.scale),
            Param::Int("splits", splits),
        ]);
        launch(
            "index_score_full",
            params,
            &[
                ("RATIO", Value::from(a.source.ratio)),
                ("HEADS", Value::from(heads)),
                ("INDEX", Value::from(index)),
                ("TOPK", Value::from(a.topk)),
                ("BLOCK", Value::Integer(128)),
                page,
                lanes,
                warps(4),
                ("num_stages", Value::Integer(2)),
            ],
            [a.q_count, splits, 1],
        )
    }
}

/// The arguments of [`SelectTopkFull`].
pub struct SelectTopkFullArgs<'a> {
    pub scores: &'a Tensor,
    pub place: Place<'a>,
    pub source: SourceRows,
    pub q_offset: usize,
    pub q_count: usize,
    pub out: &'a mut Tensor,
}

/// Exact 8-pass 4-bit radix top-k over precomputed order-preserving U32 scores.
pub struct SelectTopkFull;

impl Op for SelectTopkFull {
    const NAME: &'static str = "select_topk_full";
    type Args<'a> = SelectTopkFullArgs<'a>;

    fn arguments<'a>(a: &'a mut SelectTopkFullArgs<'_>) -> Vec<Arg<'a>> {
        let mut arguments = vec![Arg::Read(a.scores)];
        arguments.extend(a.place.arguments());
        arguments.extend(a.source.arguments());
        arguments.extend([
            Arg::from(a.q_offset),
            Arg::from(a.q_count),
            Arg::Write(a.out),
        ]);
        arguments
    }

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> Result<SelectTopkFullArgs<'a>> {
        let [
            scores,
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
        Ok(SelectTopkFullArgs {
            scores: scores.read()?,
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

struct SelectTopkFullKernel;

impl Kernel<SelectTopkFull> for SelectTopkFullKernel {
    fn launch(&self, a: SelectTopkFullArgs<'_>) -> Result<()> {
        if a.q_count == 0 {
            return Ok(());
        }
        let topk = a.out.width();
        let requests = a.place.offsets.len() - 1;
        let tokens = a.place.positions.len();
        let module = compute::module(
            RADIX_TOPK_CUDA,
            &[
                ("KERNEL", Value::Text("dsv41_select_topk_full")),
                ("RATIO", Value::from(a.source.ratio)),
                ("TOPK", Value::from(topk)),
            ],
        )?;
        let mut args = vec![
            Arg::Read(a.scores),
            Arg::Read(a.place.slots),
            Arg::Read(a.place.positions),
            Arg::Read(a.place.offsets),
            Arg::Write(a.out),
            Arg::from(a.q_offset),
            Arg::from(requests),
            Arg::from(tokens),
            Arg::from(a.source.capacity),
        ];
        compute::launch(&module, Grid::linear(a.q_count), &mut args)
    }
}

/// The arguments of [`SelectCandidateBlocks`].
pub struct SelectCandidateBlocksArgs<'a> {
    pub scores: &'a Tensor,
    pub block_scores: &'a mut Tensor,
    pub place: Place<'a>,
    pub source: SourceRows,
    pub q_offset: usize,
    pub q_count: usize,
    pub block_size: usize,
    pub out: &'a mut Tensor,
}

/// Level-1 candidate block selection at layer 20 (`candidate_source_layer_id`).
pub struct SelectCandidateBlocks;

impl Op for SelectCandidateBlocks {
    const NAME: &'static str = "select_candidate_blocks";
    type Args<'a> = SelectCandidateBlocksArgs<'a>;

    fn arguments<'a>(a: &'a mut SelectCandidateBlocksArgs<'_>) -> Vec<Arg<'a>> {
        let mut arguments = vec![Arg::Read(a.scores), Arg::Write(a.block_scores)];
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

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> Result<SelectCandidateBlocksArgs<'a>> {
        let [
            scores,
            block_scores,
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
        Ok(SelectCandidateBlocksArgs {
            scores: scores.read()?,
            block_scores: block_scores.write()?,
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

struct SelectCandidateBlocksKernel;

impl Kernel<SelectCandidateBlocks> for SelectCandidateBlocksKernel {
    fn launch(&self, a: SelectCandidateBlocksArgs<'_>) -> Result<()> {
        if a.q_count == 0 {
            return Ok(());
        }
        let topk_blocks = a.out.width();
        let max_blocks = a.block_scores.width();
        let requests = a.place.offsets.len() - 1;
        let tokens = a.place.positions.len();
        let module = compute::module(
            RADIX_TOPK_CUDA,
            &[
                ("KERNEL", Value::Text("dsv41_select_candidate_blocks")),
                ("RATIO", Value::from(a.source.ratio)),
                ("CBLOCK", Value::from(a.block_size)),
                ("TOPK_BLOCKS", Value::from(topk_blocks)),
            ],
        )?;
        let mut args = vec![
            Arg::Read(a.scores),
            Arg::Write(a.block_scores),
            Arg::Read(a.place.slots),
            Arg::Read(a.place.positions),
            Arg::Read(a.place.offsets),
            Arg::Write(a.out),
            Arg::from(a.q_offset),
            Arg::from(requests),
            Arg::from(tokens),
            Arg::from(a.source.capacity),
            Arg::from(max_blocks),
        ];
        compute::launch(&module, Grid::linear(a.q_count), &mut args)
    }
}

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
            a.scores,
            a.blk_max,
            a.place,
            a.source,
            a.q_offset,
            a.q_offset,
            a.q_count,
            a.out,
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

/// The arguments of [`SelectTopkAndBlocks`].
pub struct SelectTopkAndBlocksArgs<'a> {
    pub scores: &'a Tensor,
    pub block_scores: &'a mut Tensor,
    pub place: Place<'a>,
    pub source: SourceRows,
    pub q_offset: usize,
    pub q_count: usize,
    pub block_size: usize,
    pub out_topk: &'a mut Tensor,
    pub out_cands: &'a mut Tensor,
}

/// Fused Level-1 top-k + candidate block selection at layer 20 (`candidate_source_layer_id`),
/// computing both `out_topk` and `out_cands` in one single HBM pass over `scores`.
pub struct SelectTopkAndBlocks;

impl Op for SelectTopkAndBlocks {
    const NAME: &'static str = "select_topk_and_blocks";
    type Args<'a> = SelectTopkAndBlocksArgs<'a>;

    fn arguments<'a>(a: &'a mut SelectTopkAndBlocksArgs<'_>) -> Vec<Arg<'a>> {
        let mut arguments = vec![Arg::Read(a.scores), Arg::Write(a.block_scores)];
        arguments.extend(a.place.arguments());
        arguments.extend(a.source.arguments());
        arguments.extend([
            Arg::from(a.q_offset),
            Arg::from(a.q_count),
            Arg::from(a.block_size),
            Arg::Write(a.out_topk),
            Arg::Write(a.out_cands),
        ]);
        arguments
    }

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> Result<SelectTopkAndBlocksArgs<'a>> {
        let [
            scores,
            block_scores,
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
            out_topk,
            out_cands,
        ] = listed(Self::NAME, arguments)?;
        Ok(SelectTopkAndBlocksArgs {
            scores: scores.read()?,
            block_scores: block_scores.write()?,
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
            out_topk: out_topk.write()?,
            out_cands: out_cands.write()?,
        })
    }
}

struct SelectTopkAndBlocksKernel;

impl Kernel<SelectTopkAndBlocks> for SelectTopkAndBlocksKernel {
    fn launch(&self, a: SelectTopkAndBlocksArgs<'_>) -> Result<()> {
        if a.q_count == 0 {
            return Ok(());
        }
        let topk = a.out_topk.width();
        let topk_blocks = a.out_cands.width();
        let max_blocks = a.block_scores.width();
        let requests = a.place.offsets.len() - 1;
        let tokens = a.place.positions.len();
        let module = compute::module(
            RADIX_TOPK_CUDA,
            &[
                ("KERNEL", Value::Text("dsv41_select_topk_and_blocks")),
                ("RATIO", Value::from(a.source.ratio)),
                ("TOPK", Value::from(topk)),
                ("CBLOCK", Value::from(a.block_size)),
                ("TOPK_BLOCKS", Value::from(topk_blocks)),
            ],
        )?;
        let mut args = vec![
            Arg::Read(a.scores),
            Arg::Write(a.block_scores),
            Arg::Read(a.place.slots),
            Arg::Read(a.place.positions),
            Arg::Read(a.place.offsets),
            Arg::Write(a.out_topk),
            Arg::Write(a.out_cands),
            Arg::from(a.q_offset),
            Arg::from(requests),
            Arg::from(tokens),
            Arg::from(a.source.capacity),
            Arg::from(max_blocks),
        ];
        compute::launch(&module, Grid::linear(a.q_count), &mut args)
    }
}

/// The arguments of [`IndexScoreCandidates`].
pub struct IndexScoreCandidatesArgs<'a> {
    pub q_codes: &'a Tensor,
    pub q_scales: &'a Tensor,
    pub weights: &'a Tensor,
    pub candidates: &'a Tensor,
    pub src_plane: &'a Tensor,
    pub place: Place<'a>,
    pub source: SourceRows,
    pub topk: usize,
    pub block_size: usize,
    pub scale: f32,
    pub scores: &'a mut Tensor,
}

/// Level-2 indexer scoring: scores ONLY entries inside layer-20's candidate blocks.
pub struct IndexScoreCandidates;

impl Op for IndexScoreCandidates {
    const NAME: &'static str = "index_score_candidates";
    type Args<'a> = IndexScoreCandidatesArgs<'a>;

    fn arguments<'a>(a: &'a mut IndexScoreCandidatesArgs<'_>) -> Vec<Arg<'a>> {
        let mut arguments = vec![
            Arg::Read(a.q_codes),
            Arg::Read(a.q_scales),
            Arg::Read(a.weights),
            Arg::Read(a.candidates),
            Arg::Read(a.src_plane),
        ];
        arguments.extend(a.place.arguments());
        arguments.extend(a.source.arguments());
        arguments.extend([
            Arg::from(a.topk),
            Arg::from(a.block_size),
            Arg::from(a.scale),
            Arg::Write(a.scores),
        ]);
        arguments
    }

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> Result<IndexScoreCandidatesArgs<'a>> {
        let [
            q_codes,
            q_scales,
            weights,
            candidates,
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
            topk,
            block_size,
            scale,
            scores,
        ] = listed(Self::NAME, arguments)?;
        Ok(IndexScoreCandidatesArgs {
            q_codes: q_codes.read()?,
            q_scales: q_scales.read()?,
            weights: weights.read()?,
            candidates: candidates.read()?,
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
            topk: topk.integer()?,
            block_size: block_size.integer()?,
            scale: scale.float()?,
            scores: scores.write()?,
        })
    }
}

#[allow(clippy::too_many_arguments)]
fn launch_index_score_candidates(
    q_codes: &Tensor,
    q_scales: &Tensor,
    weights: &Tensor,
    candidates: &Tensor,
    src_plane: &Tensor,
    place: Place<'_>,
    source: SourceRows,
    q_offset: usize,
    q_count: usize,
    topk: usize,
    block_size: usize,
    scale: f32,
    scores: &mut Tensor,
    sharded: bool,
) -> Result<()> {
    let shape = q_codes.shape();
    let (q_rows, heads, index) = (shape[0], shape[1], shape[2]);
    let q_count = q_count.min(q_rows);
    if q_count == 0 {
        return Ok(());
    }
    let topk_blocks = candidates.width();
    let requests = place.offsets.len() - 1;
    let total_tokens = place.positions.len();
    let width = src_plane.width();
    let page_size = src_plane.shape()[1];
    let pitch = place.tables.width();

    let sms = device_sms()?;
    let sm100 = is_sm100()?;

    // Dispatch Blackwell `sm_100a` 14-warp 2-CTAs/SM 2D-TMA page-strided 8-consumer 4-token
    // request-grouped Level-2 candidate indexer (`dsv41_index_score_cand_g4_sm100`, 256 TMEM cols,
    // `STAGES=3`, `CHUNK_BLKS=1024`, `79,872 B` SMEM, <= 64 regs, `4` scale warps, 0 spills).
    // Targeting `wave = 2 * sms` doubles TMA/scale issue rate and page-strided split-K parallelism.
    // The query-count bounds (8 sharded, 48 unsharded) are fitted on the 128K Pareto points (1,
    // 8, 16, 32 and 64 requests of 4 tokens); no general rule is derived.
    let min_g4_q = if sharded { 8usize } else { 48usize };
    let max_g4_splits = if sharded { 64usize } else { 16usize };
    if sm100
        && heads == 32
        && index == 128
        && block_size == 8
        && source.ratio == 1
        && page_size == 64
        && (source.key_off * 2).is_multiple_of(16)
        && (width * 2).is_multiple_of(16)
        && q_count >= min_g4_q
        && total_tokens <= 4 * requests
    {
        let total_groups = if requests == total_tokens {
            total_tokens.div_ceil(4)
        } else {
            requests
        }
        .max(1);
        let active_groups = if q_count >= total_tokens {
            total_groups
        } else {
            total_groups
                .saturating_mul(q_count)
                .div_ceil(total_tokens.max(1))
                .clamp(1, total_groups)
        };
        let wave = 2 * sms;
        let splits = (wave / active_groups).clamp(1, max_g4_splits);
        let work_groups = if active_groups >= total_groups {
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
                ("kernel", Value::Text("index_score_cand_g4_sm100")),
                ("RATIO", Value::from(source.ratio)),
                ("HEADS", Value::from(heads)),
                ("INDEX", Value::from(index)),
                ("TOPK", Value::from(topk)),
                ("PAGE", Value::from(page_size)),
                ("CBLOCK", Value::from(block_size)),
                ("TOPK_BLOCKS", Value::from(topk_blocks)),
            ],
        )?;
        let mut args = vec![
            Arg::Read(q_codes),
            Arg::Read(q_scales),
            Arg::Read(weights),
            Arg::Read(candidates),
            Arg::Read(src_plane),
            Arg::Read(place.tables),
            Arg::Read(place.slots),
            Arg::Read(place.positions),
            Arg::Read(place.offsets),
            Arg::Write(scores),
            Arg::Write(&mut tmap_ws),
            Arg::from(total_pages),
            Arg::from(q_offset),
            Arg::from(q_count),
            Arg::from(requests),
            Arg::from(total_tokens),
            Arg::from(width),
            Arg::from(pitch),
            Arg::from(page_stride(src_plane)?),
            Arg::from(source.key_off),
            Arg::from(source.capacity),
            Arg::from(scale),
            Arg::from(splits),
        ];
        return compute::launch(
            &module,
            Grid {
                blocks: [grid_blocks, 1, 1],
            },
            &mut args,
        );
    }

    // Dispatch Blackwell `sm_100a` persistent (`4 CTAs/SM`) `tcgen05` Level-2 candidate
    // indexer (`M=128 x N=32 x K=128`, `tcgen05.ld.x32`, early `acc_empty` release).
    // Choosing a power-of-two `splits` in `2..=64` divides the 128 candidate slabs evenly and
    // saturates resident CTA slots without tail waves.
    if sm100 && heads == 32 && index == 128 {
        let max_ctas = 4 * sms;
        let target_splits = (2 * max_ctas) / q_count.max(1);
        let splits =
            (1usize << (usize::BITS - 1 - target_splits.max(2).leading_zeros())).clamp(2, 64);
        let grid_blocks = (q_count * splits).clamp(1, max_ctas);
        let module = compute::module(
            INDEX_SCORE_SM100,
            &[
                ("kernel", Value::Text("index_score_cand_sm100")),
                ("RATIO", Value::from(source.ratio)),
                ("HEADS", Value::from(heads)),
                ("INDEX", Value::from(index)),
                ("TOPK", Value::from(topk)),
                ("PAGE", Value::from(page_size)),
                ("CBLOCK", Value::from(block_size)),
                ("TOPK_BLOCKS", Value::from(topk_blocks)),
            ],
        )?;
        let mut args = vec![
            Arg::Read(q_codes),
            Arg::Read(q_scales),
            Arg::Read(weights),
            Arg::Read(candidates),
            Arg::Read(src_plane),
            Arg::Read(place.tables),
            Arg::Read(place.slots),
            Arg::Read(place.positions),
            Arg::Read(place.offsets),
            Arg::Write(scores),
            Arg::from(q_offset),
            Arg::from(q_count),
            Arg::from(requests),
            Arg::from(total_tokens),
            Arg::from(width),
            Arg::from(pitch),
            Arg::from(page_stride(src_plane)?),
            Arg::from(source.key_off),
            Arg::from(source.capacity),
            Arg::from(scale),
            Arg::from(splits),
        ];
        return compute::launch(
            &module,
            Grid {
                blocks: [grid_blocks, 1, 1],
            },
            &mut args,
        );
    }

    if sharded {
        return Err(evoserve::Error::new(
            "index_score_candidates_sharded requires sm_100a with 32x128 indexer",
        ));
    }

    let [page, lanes] = place.constants(src_plane);
    let sizes = place.sizes(src_plane)?;
    let splits = (2 * sms / q_count.max(1)).clamp(1, 16);

    let mut params = vec![
        Param::Read("q_codes_ptr", q_codes),
        Param::Read("q_scales_ptr", q_scales),
        Param::Read("w_ptr", weights),
        Param::Read("candidates_ptr", candidates),
        Param::Read("src_plane_ptr", src_plane),
    ];
    params.extend(place.params());
    params.push(Param::Write("scores_ptr", scores));
    params.extend(sizes);
    params.extend([
        Param::Int("key", source.key_off),
        Param::Int("capacity", source.capacity),
        Param::Float("scale", scale),
        Param::Int("splits", splits),
    ]);
    launch(
        "index_score_candidates",
        params,
        &[
            ("RATIO", Value::from(source.ratio)),
            ("HEADS", Value::from(heads)),
            ("INDEX", Value::from(index)),
            ("TOPK", Value::from(topk)),
            ("CBLOCK", Value::from(block_size)),
            ("TOPK_BLOCKS", Value::from(topk_blocks)),
            ("BLOCK", Value::Integer(128)),
            page,
            lanes,
            warps(4),
            ("num_stages", Value::Integer(2)),
        ],
        [q_count, splits, 1],
    )
}

struct IndexScoreCandidatesKernel;

impl Kernel<IndexScoreCandidates> for IndexScoreCandidatesKernel {
    fn launch(&self, a: IndexScoreCandidatesArgs<'_>) -> Result<()> {
        let q_count = a.q_codes.len();
        launch_index_score_candidates(
            a.q_codes,
            a.q_scales,
            a.weights,
            a.candidates,
            a.src_plane,
            a.place,
            a.source,
            0,
            q_count,
            a.topk,
            a.block_size,
            a.scale,
            a.scores,
            false,
        )
    }
}

/// The arguments of [`SelectTopkCandidates`].
pub struct SelectTopkCandidatesArgs<'a> {
    pub scores: &'a Tensor,
    pub candidates: &'a Tensor,
    pub place: Place<'a>,
    pub source: SourceRows,
    pub block_size: usize,
    pub out: &'a mut Tensor,
}

/// Selects top-K entries from compact candidate scores and restores original entry indices.
pub struct SelectTopkCandidates;

impl Op for SelectTopkCandidates {
    const NAME: &'static str = "select_topk_candidates";
    type Args<'a> = SelectTopkCandidatesArgs<'a>;

    fn arguments<'a>(a: &'a mut SelectTopkCandidatesArgs<'_>) -> Vec<Arg<'a>> {
        let mut arguments = vec![Arg::Read(a.scores), Arg::Read(a.candidates)];
        arguments.extend(a.place.arguments());
        arguments.extend(a.source.arguments());
        arguments.extend([Arg::from(a.block_size), Arg::Write(a.out)]);
        arguments
    }

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> Result<SelectTopkCandidatesArgs<'a>> {
        let [
            scores,
            candidates,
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
            block_size,
            out,
        ] = listed(Self::NAME, arguments)?;
        Ok(SelectTopkCandidatesArgs {
            scores: scores.read()?,
            candidates: candidates.read()?,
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
            block_size: block_size.integer()?,
            out: out.write()?,
        })
    }
}

fn launch_select_topk_candidates(
    scores: &Tensor,
    candidates: &Tensor,
    place: Place<'_>,
    source: SourceRows,
    q_offset: usize,
    block_size: usize,
    out: &mut Tensor,
) -> Result<()> {
    let q_count = out.len();
    if q_count == 0 {
        return Ok(());
    }
    let topk = out.width();
    let topk_blocks = candidates.width();
    let requests = place.offsets.len() - 1;
    let total_tokens = place.positions.len();
    let module = compute::module(
        RADIX_TOPK_CUDA,
        &[
            ("KERNEL", Value::Text("dsv41_select_topk_candidates")),
            ("RATIO", Value::from(source.ratio)),
            ("TOPK", Value::from(topk)),
            ("CBLOCK", Value::from(block_size)),
            ("TOPK_BLOCKS", Value::from(topk_blocks)),
        ],
    )?;
    let mut args = vec![
        Arg::Read(scores),
        Arg::Read(candidates),
        Arg::Read(place.slots),
        Arg::Read(place.positions),
        Arg::Read(place.offsets),
        Arg::Write(out),
        Arg::from(q_offset),
        Arg::from(requests),
        Arg::from(total_tokens),
        Arg::from(source.capacity),
    ];
    compute::launch(&module, Grid::linear(q_count), &mut args)
}

struct SelectTopkCandidatesKernel;

impl Kernel<SelectTopkCandidates> for SelectTopkCandidatesKernel {
    fn launch(&self, a: SelectTopkCandidatesArgs<'_>) -> Result<()> {
        launch_select_topk_candidates(
            a.scores,
            a.candidates,
            a.place,
            a.source,
            0,
            a.block_size,
            a.out,
        )
    }
}

/// The arguments of [`SliceSwizzledScales`].
pub struct SliceSwizzledScalesArgs<'a> {
    pub src: &'a Tensor,
    pub shard_off: usize,
    pub shard_len: usize,
    pub k_sf: usize,
    pub out_swizzled: bool,
    pub dst: &'a mut Tensor,
}

/// Extracts a contiguous row slice `[shard_off .. shard_off + shard_len)` from a 1D `sm_100a`
/// `128x4`-swizzled `VEC32_UE8M0` scale tensor into either a 1D pre-swizzled tensor (for
/// `Mxfp8Gemm`) or a 2D row-major tensor (for `BlockLinear`).
pub struct SliceSwizzledScales;

impl Op for SliceSwizzledScales {
    const NAME: &'static str = "slice_swizzled_scales";
    type Args<'a> = SliceSwizzledScalesArgs<'a>;

    fn arguments<'a>(a: &'a mut SliceSwizzledScalesArgs<'_>) -> Vec<Arg<'a>> {
        vec![
            Arg::Read(a.src),
            Arg::from(a.shard_off),
            Arg::from(a.shard_len),
            Arg::from(a.k_sf),
            Arg::from(usize::from(a.out_swizzled)),
            Arg::Write(a.dst),
        ]
    }

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> Result<SliceSwizzledScalesArgs<'a>> {
        let [src, shard_off, shard_len, k_sf, out_swizzled, dst] = listed(Self::NAME, arguments)?;
        Ok(SliceSwizzledScalesArgs {
            src: src.read()?,
            shard_off: shard_off.integer()?,
            shard_len: shard_len.integer()?,
            k_sf: k_sf.integer()?,
            out_swizzled: out_swizzled.integer::<usize>()? != 0,
            dst: dst.write()?,
        })
    }
}

struct SliceSwizzledScalesKernel;

impl Kernel<SliceSwizzledScales> for SliceSwizzledScalesKernel {
    fn launch(&self, a: SliceSwizzledScalesArgs<'_>) -> Result<()> {
        if a.shard_len == 0 || a.k_sf == 0 {
            return Ok(());
        }
        let k_sf_tiles = a.k_sf.div_ceil(4);
        let work = if a.out_swizzled {
            a.shard_len.next_multiple_of(128) * k_sf_tiles
        } else {
            a.shard_len * a.k_sf
        };
        let grid_blocks = work.div_ceil(256).max(1);
        let module = compute::module(
            INDEX_SCORE_SM100,
            &[("kernel", Value::Text("slice_swizzled_scales"))],
        )?;
        let mut args = vec![
            Arg::Read(a.src),
            Arg::Write(a.dst),
            Arg::from(a.shard_off),
            Arg::from(a.shard_len),
            Arg::from(a.k_sf),
            Arg::from(usize::from(a.out_swizzled)),
        ];
        compute::launch(&module, Grid::linear(grid_blocks), &mut args)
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

/// The arguments of [`IndexScoreCandidatesSharded`].
pub struct IndexScoreCandidatesShardedArgs<'a> {
    pub q_codes: &'a Tensor,
    pub q_scales: &'a Tensor,
    pub weights: &'a Tensor,
    pub candidates: &'a Tensor,
    pub src_plane: &'a Tensor,
    pub place: Place<'a>,
    pub source: SourceRows,
    pub q_offset: usize,
    pub q_count: usize,
    pub topk: usize,
    pub block_size: usize,
    pub scale: f32,
    pub scores: &'a mut Tensor,
}

/// TP-sharded Level-2 candidate-filtered indexer scoring over shard-local inputs starting at
/// global token `q_offset`.
pub struct IndexScoreCandidatesSharded;

impl Op for IndexScoreCandidatesSharded {
    const NAME: &'static str = "index_score_candidates_sharded";
    type Args<'a> = IndexScoreCandidatesShardedArgs<'a>;

    fn arguments<'a>(a: &'a mut IndexScoreCandidatesShardedArgs<'_>) -> Vec<Arg<'a>> {
        let mut arguments = vec![
            Arg::Read(a.q_codes),
            Arg::Read(a.q_scales),
            Arg::Read(a.weights),
            Arg::Read(a.candidates),
            Arg::Read(a.src_plane),
        ];
        arguments.extend(a.place.arguments());
        arguments.extend(a.source.arguments());
        arguments.extend([
            Arg::from(a.q_offset),
            Arg::from(a.q_count),
            Arg::from(a.topk),
            Arg::from(a.block_size),
            Arg::from(a.scale),
            Arg::Write(a.scores),
        ]);
        arguments
    }

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> Result<IndexScoreCandidatesShardedArgs<'a>> {
        let [
            q_codes,
            q_scales,
            weights,
            candidates,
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
            block_size,
            scale,
            scores,
        ] = listed(Self::NAME, arguments)?;
        Ok(IndexScoreCandidatesShardedArgs {
            q_codes: q_codes.read()?,
            q_scales: q_scales.read()?,
            weights: weights.read()?,
            candidates: candidates.read()?,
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
            block_size: block_size.integer()?,
            scale: scale.float()?,
            scores: scores.write()?,
        })
    }
}

struct IndexScoreCandidatesShardedKernel;

impl Kernel<IndexScoreCandidatesSharded> for IndexScoreCandidatesShardedKernel {
    fn launch(&self, a: IndexScoreCandidatesShardedArgs<'_>) -> Result<()> {
        launch_index_score_candidates(
            a.q_codes,
            a.q_scales,
            a.weights,
            a.candidates,
            a.src_plane,
            a.place,
            a.source,
            a.q_offset,
            a.q_count,
            a.topk,
            a.block_size,
            a.scale,
            a.scores,
            true,
        )
    }
}

/// The arguments of [`SelectTopkCandidatesSharded`].
pub struct SelectTopkCandidatesShardedArgs<'a> {
    pub scores: &'a Tensor,
    pub candidates: &'a Tensor,
    pub place: Place<'a>,
    pub source: SourceRows,
    pub q_offset: usize,
    pub block_size: usize,
    pub out: &'a mut Tensor,
}

/// TP-sharded Level-2 candidate top-k reading global `place` at `q_offset + local_q` and writing
/// shard-local `out[local_q]`.
pub struct SelectTopkCandidatesSharded;

impl Op for SelectTopkCandidatesSharded {
    const NAME: &'static str = "select_topk_candidates_sharded";
    type Args<'a> = SelectTopkCandidatesShardedArgs<'a>;

    fn arguments<'a>(a: &'a mut SelectTopkCandidatesShardedArgs<'_>) -> Vec<Arg<'a>> {
        let mut arguments = vec![Arg::Read(a.scores), Arg::Read(a.candidates)];
        arguments.extend(a.place.arguments());
        arguments.extend(a.source.arguments());
        arguments.extend([
            Arg::from(a.q_offset),
            Arg::from(a.block_size),
            Arg::Write(a.out),
        ]);
        arguments
    }

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> Result<SelectTopkCandidatesShardedArgs<'a>> {
        let [
            scores,
            candidates,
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
            block_size,
            out,
        ] = listed(Self::NAME, arguments)?;
        Ok(SelectTopkCandidatesShardedArgs {
            scores: scores.read()?,
            candidates: candidates.read()?,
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
            block_size: block_size.integer()?,
            out: out.write()?,
        })
    }
}

struct SelectTopkCandidatesShardedKernel;

impl Kernel<SelectTopkCandidatesSharded> for SelectTopkCandidatesShardedKernel {
    fn launch(&self, a: SelectTopkCandidatesShardedArgs<'_>) -> Result<()> {
        launch_select_topk_candidates(
            a.scores,
            a.candidates,
            a.place,
            a.source,
            a.q_offset,
            a.block_size,
            a.out,
        )
    }
}

pub(super) fn register() {
    register::kernel::<IndexScoreFull>("", IndexScoreFullKernel);
    register::kernel::<SelectTopkFull>("", SelectTopkFullKernel);
    register::kernel::<SelectCandidateBlocks>("", SelectCandidateBlocksKernel);
    register::kernel::<SelectTopkAndBlocks>("", SelectTopkAndBlocksKernel);
    register::kernel::<IndexScoreFullBlkmax>("", IndexScoreFullBlkmaxKernel);
    register::kernel::<SelectTopkFullBlkmax>("", SelectTopkFullBlkmaxKernel);
    register::kernel::<SelectCandidateBlocksBlkmax>("", SelectCandidateBlocksBlkmaxKernel);
    register::kernel::<IndexScoreCandidates>("", IndexScoreCandidatesKernel);
    register::kernel::<SelectTopkCandidates>("", SelectTopkCandidatesKernel);
    register::kernel::<SliceSwizzledScales>("", SliceSwizzledScalesKernel);
    register::kernel::<IndexScoreFullBlkmaxSharded>("", IndexScoreFullBlkmaxShardedKernel);
    register::kernel::<SelectTopkFullBlkmaxSharded>("", SelectTopkFullBlkmaxShardedKernel);
    register::kernel::<SelectCandidateBlocksBlkmaxSharded>(
        "",
        SelectCandidateBlocksBlkmaxShardedKernel,
    );
    register::kernel::<IndexScoreCandidatesSharded>("", IndexScoreCandidatesShardedKernel);
    register::kernel::<SelectTopkCandidatesSharded>("", SelectTopkCandidatesShardedKernel);
}

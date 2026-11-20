//! Two-level 128K sparse indexer scoring and exact radix / block-max top-k selection kernels.

use uniserve::compute::{self, Arg, File, Grid, Source, Value};
use uniserve::kernel::{Kernel, Op, listed};
use uniserve::tensor::{DType, Tensor};
use uniserve::{Result, register};

use super::kv::{Place, SourceRows};
use super::{DEVICE_SMS, LINEAR_PROGRAMS, Param, launch, warps};

/// Blackwell `sm_100a` CUDA C++ 128K radix top-k kernels (`Source::Cuda`).
const RADIX_TOPK_CUDA: Source = Source::Cuda {
    files: &[
        File {
            path: "radix_topk.cu",
            text: include_str!("../radix_topk.cu"),
        },
        File {
            path: "radix_topk_build.py",
            text: include_str!("../radix_topk_build.py"),
        },
    ],
    module: "radix_topk_build",
};

/// Self-authored Blackwell `sm_100a` CUDA C++ / `tcgen05` MXFP4 Indexer cubins.
const INDEX_SCORE_SM100: Source = Source::Cuda {
    files: &[
        File {
            path: "index_score_sm100_build.py",
            text: include_str!("../index_score_sm100_build.py"),
        },
        File {
            path: "index_score_sm100.cu",
            text: include_str!("../index_score_sm100.cu"),
        },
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
            Arg::Integer(a.q_offset),
            Arg::Integer(a.q_count),
            Arg::Integer(a.topk),
            Arg::Float(a.scale),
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

        // Dispatch Blackwell `sm_100a` persistent 7-warp STAGES=4 hardware 2D-TMA
        // (`16U4_ALIGN16B`, `SWIZZLE_128B`, `L2_EVICT_LAST`) `tcgen05` Level-1 indexer on all
        // Decode/Verify batches (`<= 4` query tokens per request, packing `4 x 32 = 128` heads
        // per CTA). Wave-exact `splits` matches the `304`-CTA (2 CTAs/SM) persistent wave count
        // across BS=1..128 without oversplitting small per-CTA slab runs.
        if heads == 32
            && index == 128
            && page_size == 64
            && matches!(a.source.ratio, 1 | 2)
            && (a.source.key_off * 2).is_multiple_of(16)
            && (width * 2).is_multiple_of(16)
            && tokens <= 4 * requests
        {
            let active_reqs = a.q_count.div_ceil(4).clamp(1, requests.max(1));
            let splits = if active_reqs >= 96 {
                7
            } else if active_reqs >= 24 {
                9
            } else if active_reqs >= 16 {
                19
            } else if active_reqs >= 8 {
                38
            } else {
                (2 * DEVICE_SMS / active_reqs).clamp(19, 2 * DEVICE_SMS)
            };
            let grid_blocks = (requests * splits).clamp(1, 2 * DEVICE_SMS);
            let total_plane_rows = a.src_plane.len() * page_size;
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
                Arg::Integer(total_plane_rows),
                Arg::Integer(a.q_offset),
                Arg::Integer(a.q_count),
                Arg::Integer(requests),
                Arg::Integer(tokens),
                Arg::Integer(width),
                Arg::Integer(pitch),
                Arg::Integer(a.source.key_off),
                Arg::Integer(a.source.capacity),
                Arg::Float(a.scale),
                Arg::Integer(splits),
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
        let sizes = a.place.sizes(a.src_plane);
        let splits = (LINEAR_PROGRAMS / a.q_count.max(1)).clamp(1, 32);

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
            Arg::Integer(a.q_offset),
            Arg::Integer(a.q_count),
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
            Arg::Integer(a.q_offset),
            Arg::Integer(requests),
            Arg::Integer(tokens),
            Arg::Integer(a.source.capacity),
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
            Arg::Integer(a.q_offset),
            Arg::Integer(a.q_count),
            Arg::Integer(a.block_size),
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
            Arg::Integer(a.q_offset),
            Arg::Integer(requests),
            Arg::Integer(tokens),
            Arg::Integer(a.source.capacity),
            Arg::Integer(max_blocks),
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
            Arg::Integer(a.q_offset),
            Arg::Integer(a.q_count),
            Arg::Integer(a.topk),
            Arg::Float(a.scale),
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

struct IndexScoreFullBlkmaxKernel;

impl Kernel<IndexScoreFullBlkmax> for IndexScoreFullBlkmaxKernel {
    fn launch(&self, a: IndexScoreFullBlkmaxArgs<'_>) -> Result<()> {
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
        let max_blocks = a.blk_max.width();

        let active_reqs = a.q_count.div_ceil(4).clamp(1, requests.max(1));
        let splits = if active_reqs >= 96 {
            7
        } else if active_reqs >= 24 {
            9
        } else if active_reqs >= 16 {
            19
        } else if active_reqs >= 8 {
            38
        } else {
            (2 * DEVICE_SMS / active_reqs).clamp(19, 2 * DEVICE_SMS)
        };
        let grid_blocks = (requests * splits).clamp(1, 2 * DEVICE_SMS);
        let total_plane_rows = a.src_plane.len() * page_size;
        let mut tmap_ws = Tensor::temporary(&[(grid_blocks + 1) * 128], DType::U8);
        let module = compute::module(
            INDEX_SCORE_SM100,
            &[
                ("kernel", Value::Text("index_score_full_blkmax_sm100")),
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
            Arg::Write(a.blk_max),
            Arg::Write(&mut tmap_ws),
            Arg::Integer(total_plane_rows),
            Arg::Integer(a.q_offset),
            Arg::Integer(a.q_count),
            Arg::Integer(requests),
            Arg::Integer(tokens),
            Arg::Integer(width),
            Arg::Integer(pitch),
            Arg::Integer(a.source.key_off),
            Arg::Integer(a.source.capacity),
            Arg::Integer(max_blocks),
            Arg::Float(a.scale),
            Arg::Integer(splits),
        ];
        compute::launch(
            &module,
            Grid {
                blocks: [grid_blocks, 1, 1],
            },
            &mut args,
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
            Arg::Integer(a.q_offset),
            Arg::Integer(a.q_count),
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

struct SelectTopkFullBlkmaxKernel;

impl Kernel<SelectTopkFullBlkmax> for SelectTopkFullBlkmaxKernel {
    fn launch(&self, a: SelectTopkFullBlkmaxArgs<'_>) -> Result<()> {
        if a.q_count == 0 {
            return Ok(());
        }
        let topk = a.out.width();
        let max_blocks = a.blk_max.width();
        let module = compute::module(
            RADIX_TOPK_CUDA,
            &[
                ("KERNEL", Value::Text("dsv41_select_topk_full_blkmax")),
                ("RATIO", Value::from(a.source.ratio)),
                ("TOPK", Value::from(topk)),
            ],
        )?;
        let mut args = vec![
            Arg::Read(a.scores),
            Arg::Read(a.blk_max),
            Arg::Read(a.place.slots),
            Arg::Read(a.place.positions),
            Arg::Write(a.out),
            Arg::Integer(a.q_offset),
            Arg::Integer(a.source.capacity),
            Arg::Integer(max_blocks),
        ];
        compute::launch(&module, Grid::linear(a.q_count), &mut args)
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
            Arg::Integer(a.q_offset),
            Arg::Integer(a.q_count),
            Arg::Integer(a.block_size),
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

struct SelectCandidateBlocksBlkmaxKernel;

impl Kernel<SelectCandidateBlocksBlkmax> for SelectCandidateBlocksBlkmaxKernel {
    fn launch(&self, a: SelectCandidateBlocksBlkmaxArgs<'_>) -> Result<()> {
        if a.q_count == 0 {
            return Ok(());
        }
        let topk_blocks = a.out.width();
        let max_blocks = a.blk_max.width();
        let module = compute::module(
            RADIX_TOPK_CUDA,
            &[
                (
                    "KERNEL",
                    Value::Text("dsv41_select_candidate_blocks_blkmax"),
                ),
                ("RATIO", Value::from(a.source.ratio)),
                ("CBLOCK", Value::from(a.block_size)),
                ("TOPK_BLOCKS", Value::from(topk_blocks)),
            ],
        )?;
        let mut args = vec![
            Arg::Read(a.blk_max),
            Arg::Read(a.place.slots),
            Arg::Read(a.place.positions),
            Arg::Write(a.out),
            Arg::Integer(a.q_offset),
            Arg::Integer(a.source.capacity),
            Arg::Integer(max_blocks),
        ];
        compute::launch(&module, Grid::linear(a.q_count), &mut args)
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
            Arg::Integer(a.q_offset),
            Arg::Integer(a.q_count),
            Arg::Integer(a.block_size),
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
            Arg::Integer(a.q_offset),
            Arg::Integer(requests),
            Arg::Integer(tokens),
            Arg::Integer(a.source.capacity),
            Arg::Integer(max_blocks),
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
            Arg::Integer(a.topk),
            Arg::Integer(a.block_size),
            Arg::Float(a.scale),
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

struct IndexScoreCandidatesKernel;

impl Kernel<IndexScoreCandidates> for IndexScoreCandidatesKernel {
    fn launch(&self, a: IndexScoreCandidatesArgs<'_>) -> Result<()> {
        let shape = a.q_codes.shape();
        let (tokens, heads, index) = (shape[0], shape[1], shape[2]);
        if tokens == 0 {
            return Ok(());
        }
        let topk_blocks = a.candidates.width();
        let requests = a.place.offsets.len() - 1;
        let width = a.src_plane.width();
        let page_size = a.src_plane.shape()[1];
        let pitch = a.place.tables.width();

        // Dispatch Blackwell `sm_100a` 4-token request-grouped Level-2 candidate indexer
        // (`dsv41_index_score_cand_g4_sm100`, 2 CTAs/SM, `M=128 x N=128 x K=128`) on mid/high-BS
        // verify batches (`tokens >= 48`): deduplicates candidate blocks across each 4-token group
        // for 1.60x-1.98x speedup with bit-exact parity. Low-BS (`tokens < 48`) keeps the 4-CTA/SM
        // per-token kernel (`dsv41_index_score_cand_sm100`).
        if heads == 32
            && index == 128
            && a.block_size == 8
            && a.source.ratio == 1
            && page_size == 64
            && a.source.capacity <= 131_072
            && tokens >= 48
            && tokens <= 4 * requests
        {
            let num_groups = if requests == tokens {
                tokens.div_ceil(4)
            } else {
                requests
            }
            .max(1);
            let splits = (2 * DEVICE_SMS / num_groups).clamp(1, 32);
            let grid_blocks = (num_groups * splits).clamp(1, 2 * DEVICE_SMS);
            let module = compute::module(
                INDEX_SCORE_SM100,
                &[
                    ("kernel", Value::Text("index_score_cand_g4_sm100")),
                    ("RATIO", Value::from(a.source.ratio)),
                    ("HEADS", Value::from(heads)),
                    ("INDEX", Value::from(index)),
                    ("TOPK", Value::from(a.topk)),
                    ("PAGE", Value::from(page_size)),
                    ("CBLOCK", Value::from(a.block_size)),
                    ("TOPK_BLOCKS", Value::from(topk_blocks)),
                ],
            )?;
            let mut args = vec![
                Arg::Read(a.q_codes),
                Arg::Read(a.q_scales),
                Arg::Read(a.weights),
                Arg::Read(a.candidates),
                Arg::Read(a.src_plane),
                Arg::Read(a.place.tables),
                Arg::Read(a.place.slots),
                Arg::Read(a.place.positions),
                Arg::Read(a.place.offsets),
                Arg::Write(a.scores),
                Arg::Integer(requests),
                Arg::Integer(tokens),
                Arg::Integer(width),
                Arg::Integer(pitch),
                Arg::Integer(a.source.key_off),
                Arg::Integer(a.source.capacity),
                Arg::Float(a.scale),
                Arg::Integer(splits),
            ];
            return compute::launch(
                &module,
                Grid {
                    blocks: [grid_blocks, 1, 1],
                },
                &mut args,
            );
        }

        // Dispatch Blackwell `sm_100a` persistent `608`-CTA (`4 CTAs/SM`) `tcgen05` Level-2
        // candidate indexer (`M=128 x N=32 x K=128`, `tcgen05.ld.x32`, early `acc_empty` release).
        // Choosing a power-of-two `splits` in `2..=64` divides the 128 candidate slabs evenly and
        // saturates all 608 resident CTA slots with zero tail waves across BS=1..128.
        if heads == 32 && index == 128 {
            let max_ctas = 4 * DEVICE_SMS;
            let target_splits = (2 * max_ctas) / tokens.max(1);
            let splits = if target_splits >= 64 {
                64
            } else if target_splits >= 32 {
                32
            } else if target_splits >= 16 {
                16
            } else if target_splits >= 8 {
                8
            } else if target_splits >= 4 {
                4
            } else {
                2
            };
            let grid_blocks = (tokens * splits).clamp(1, max_ctas);
            let module = compute::module(
                INDEX_SCORE_SM100,
                &[
                    ("kernel", Value::Text("index_score_cand_sm100")),
                    ("RATIO", Value::from(a.source.ratio)),
                    ("HEADS", Value::from(heads)),
                    ("INDEX", Value::from(index)),
                    ("TOPK", Value::from(a.topk)),
                    ("PAGE", Value::from(page_size)),
                    ("CBLOCK", Value::from(a.block_size)),
                    ("TOPK_BLOCKS", Value::from(topk_blocks)),
                ],
            )?;
            let mut args = vec![
                Arg::Read(a.q_codes),
                Arg::Read(a.q_scales),
                Arg::Read(a.weights),
                Arg::Read(a.candidates),
                Arg::Read(a.src_plane),
                Arg::Read(a.place.tables),
                Arg::Read(a.place.slots),
                Arg::Read(a.place.positions),
                Arg::Read(a.place.offsets),
                Arg::Write(a.scores),
                Arg::Integer(requests),
                Arg::Integer(tokens),
                Arg::Integer(width),
                Arg::Integer(pitch),
                Arg::Integer(a.source.key_off),
                Arg::Integer(a.source.capacity),
                Arg::Float(a.scale),
                Arg::Integer(splits),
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
        let sizes = a.place.sizes(a.src_plane);
        let splits = (LINEAR_PROGRAMS / tokens.max(1)).clamp(1, 16);

        let mut params = vec![
            Param::Read("q_codes_ptr", a.q_codes),
            Param::Read("q_scales_ptr", a.q_scales),
            Param::Read("w_ptr", a.weights),
            Param::Read("candidates_ptr", a.candidates),
            Param::Read("src_plane_ptr", a.src_plane),
        ];
        params.extend(a.place.params());
        params.push(Param::Write("scores_ptr", a.scores));
        params.extend(sizes);
        params.extend([
            Param::Int("key", a.source.key_off),
            Param::Int("capacity", a.source.capacity),
            Param::Float("scale", a.scale),
            Param::Int("splits", splits),
        ]);
        launch(
            "index_score_candidates",
            params,
            &[
                ("RATIO", Value::from(a.source.ratio)),
                ("HEADS", Value::from(heads)),
                ("INDEX", Value::from(index)),
                ("TOPK", Value::from(a.topk)),
                ("CBLOCK", Value::from(a.block_size)),
                ("TOPK_BLOCKS", Value::from(topk_blocks)),
                ("BLOCK", Value::Integer(128)),
                page,
                lanes,
                warps(4),
                ("num_stages", Value::Integer(2)),
            ],
            [tokens, splits, 1],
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
        arguments.extend([Arg::Integer(a.block_size), Arg::Write(a.out)]);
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

struct SelectTopkCandidatesKernel;

impl Kernel<SelectTopkCandidates> for SelectTopkCandidatesKernel {
    fn launch(&self, a: SelectTopkCandidatesArgs<'_>) -> Result<()> {
        let tokens = a.out.len();
        if tokens == 0 {
            return Ok(());
        }
        let topk = a.out.width();
        let topk_blocks = a.candidates.width();
        let requests = a.place.offsets.len() - 1;
        let module = compute::module(
            RADIX_TOPK_CUDA,
            &[
                ("KERNEL", Value::Text("dsv41_select_topk_candidates")),
                ("RATIO", Value::from(a.source.ratio)),
                ("TOPK", Value::from(topk)),
                ("CBLOCK", Value::from(a.block_size)),
                ("TOPK_BLOCKS", Value::from(topk_blocks)),
            ],
        )?;
        let mut args = vec![
            Arg::Read(a.scores),
            Arg::Read(a.candidates),
            Arg::Read(a.place.slots),
            Arg::Read(a.place.positions),
            Arg::Read(a.place.offsets),
            Arg::Write(a.out),
            Arg::Integer(requests),
            Arg::Integer(tokens),
            Arg::Integer(a.source.capacity),
        ];
        compute::launch(&module, Grid::linear(tokens), &mut args)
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
}

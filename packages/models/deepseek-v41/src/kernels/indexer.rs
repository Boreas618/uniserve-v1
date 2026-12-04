//! Two-level 128K sparse indexer scoring and exact radix / block-max top-k selection kernels.

mod blkmax;
mod candidates;
mod reindex;
mod sources;

use evoserve::compute::{self, Arg, Grid, Value};
use evoserve::kernel::{Kernel, Op, listed};
use evoserve::tensor::{DType, Tensor};
use evoserve::{Result, register};

pub use blkmax::*;
pub use candidates::*;
pub use reindex::*;
use sources::{INDEX_SCORE_SM100, RADIX_TOPK_CUDA};

use super::kv::{Place, SourceRows, page_stride};
use super::{Param, device_sms, is_sm100, launch, warps};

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

pub(super) fn register() {
    register::kernel::<IndexScoreFull>("", IndexScoreFullKernel);
    register::kernel::<SelectTopkFull>("", SelectTopkFullKernel);
    register::kernel::<SelectCandidateBlocks>("", SelectCandidateBlocksKernel);
    register::kernel::<SelectTopkAndBlocks>("", SelectTopkAndBlocksKernel);
    register::kernel::<SliceSwizzledScales>("", SliceSwizzledScalesKernel);
    blkmax::register();
    candidates::register();
}

//! Blackwell `sm_100a` non-TMEM auxiliary-stream attention overlap operators:
//! - [`AttnOverlapWeightsProj`]: non-TMEM BF16 warp-MMA (`m16n8k16`) `indexer.weights_proj`
//!   projection replacing non-PDL cuBLASLt `Gemm`, runnable on `main_stream` or `attn_aux`.
//! - [`AttnOverlapCompress`]: non-TMEM KV compression (`NVFP4` entry + `MXFP4` index key)
//!   overlapped on `attn_aux` behind `SliceSwizzledScales + indexer.wq_b + RopeHeadsIndex`.
//! - [`AttnOverlapSelectTopkFullBlkmax`], [`AttnOverlapSelectTopkCandidates`], and
//!   [`AttnOverlapSelectCandidateBlocksBlkmax`]: non-TMEM 512-thread radix top-k selectors
//!   overlapped on `attn_aux` behind main-stream `Attention::wq_b` and `lamport_all_gather_i32`.
//! - [`AttnOverlapJoin`]: joins `main_stream` after `attn_aux` while keeping aux-active
//!   temporary tensors live in the IR graph to prevent memory-planner aliasing.

use evoserve::compute::{self, Arg, Grid, Source};
use evoserve::kernel::{Kernel, Op, listed};
use evoserve::tensor::Tensor;
use evoserve::{Result, register};

use super::kv::{Place, SourceRows, page_stride};
use super::rope::Rotation;

/// Launch `attn_overlap_sm100` op on the auxiliary stream (`slot.aux`).
pub const ATTN_OVL_ON_AUX: usize = 1 << 0;
/// Record `main_stream` fork event and make `slot.aux` wait before launching.
pub const ATTN_OVL_FORK: usize = 1 << 1;
/// Record `slot.join` event on `slot.aux` after launching.
pub const ATTN_OVL_MARK_JOIN: usize = 1 << 2;

/// Self-authored Blackwell `sm_100a` native non-TMEM attention overlap library (single `.so` so
/// every fork, aux launch, and join shares one isolated `evoserve_overlap::registry()`).
const ATTN_OVERLAP_SM100: Source = Source::Cuda {
    files: &[
        evoserve::kernel_file!("attn_overlap_sm100_build.py", "attn_overlap_sm100_build.py"),
        evoserve::kernel_file!("attn_overlap_sm100.cu", "attn_overlap_sm100.cu"),
        evoserve::kernel_file!("overlap_streams.cuh", "overlap_streams.cuh"),
    ],
    module: "attn_overlap_sm100_build",
};

fn launch_attn_overlap(args: &mut [Arg<'_>; 27]) -> Result<()> {
    let module = compute::module(ATTN_OVERLAP_SM100, &[])?;
    compute::launch(&module, Grid::linear(1), args)
}

operator! {
    /// Non-TMEM BF16 warp-MMA `out = bf16(x @ weight^T)` (`indexer.weights_proj`), launchable on
    /// `main_stream` (`flags == 0`) or overlapped on `attn_aux` via `ATTN_OVL_*` flags.
    AttnOverlapWeightsProj, AttnOverlapWeightsProjArgs = "attn_overlap_weights_proj" {
        x: read,
        weight: read,
        out: write,
        flags: integer,
    }
}

struct AttnOverlapWeightsProjKernel;

impl Kernel<AttnOverlapWeightsProj> for AttnOverlapWeightsProjKernel {
    fn launch(&self, a: AttnOverlapWeightsProjArgs<'_>) -> Result<()> {
        let (rows, depth) = (a.x.len(), a.x.width());
        let cols = a.weight.len();
        if rows == 0 || cols == 0 {
            return Ok(());
        }
        let mut args: [Arg<'_>; 27] = [
            Arg::Read(a.x),
            Arg::Read(a.weight),
            Arg::from(0i64),
            Arg::from(0i64),
            Arg::from(0i64),
            Arg::from(0i64),
            Arg::from(0i64),
            Arg::from(0i64),
            Arg::from(0i64),
            Arg::from(0i64),
            Arg::from(0i64),
            Arg::Write(&mut *a.out),
            Arg::from(rows),
            Arg::from(cols),
            Arg::from(depth),
            Arg::from(0i64),
            Arg::from(0i64),
            Arg::from(0i64),
            Arg::from(0i64),
            Arg::from(0i64),
            Arg::from(0i64),
            Arg::from(0.0f32),
            Arg::from(0.0f32),
            Arg::from(0.0f32),
            Arg::from(0.0f32),
            Arg::from(0i64),
            Arg::from(a.flags),
        ];
        launch_attn_overlap(&mut args)
    }
}

/// The arguments of [`AttnOverlapCompress`].
pub struct AttnOverlapCompressArgs<'a> {
    pub projections: &'a Tensor,
    pub norm: &'a Tensor,
    pub wk: &'a Tensor,
    pub k_norm: &'a Tensor,
    pub rotation: Rotation<'a>,
    pub src_plane: &'a mut Tensor,
    pub pool_kv_plane: &'a Tensor,
    pub pool_sc_plane: &'a Tensor,
    pub place: Place<'a>,
    pub source: SourceRows,
    pub eps: f32,
    pub flags: usize,
}

/// Non-TMEM KV compression (`compress_aux_sm100`) overlapped on `attn_aux`.
pub struct AttnOverlapCompress;

impl Op for AttnOverlapCompress {
    const NAME: &'static str = "attn_overlap_compress";
    type Args<'a> = AttnOverlapCompressArgs<'a>;

    fn arguments<'a>(a: &'a mut AttnOverlapCompressArgs<'_>) -> Vec<Arg<'a>> {
        let mut arguments = vec![
            Arg::Read(a.projections),
            Arg::Read(a.norm),
            Arg::Read(a.wk),
            Arg::Read(a.k_norm),
            Arg::Read(a.pool_kv_plane),
            Arg::Read(a.pool_sc_plane),
        ];
        arguments.extend(a.rotation.arguments());
        arguments.extend(a.place.arguments());
        arguments.extend(a.source.arguments());
        arguments.extend([
            Arg::from(a.eps),
            Arg::from(a.flags),
            Arg::Write(a.src_plane),
        ]);
        arguments
    }

    fn from_arguments<'a>(arguments: Vec<Arg<'a>>) -> Result<AttnOverlapCompressArgs<'a>> {
        let [
            projections,
            norm,
            wk,
            k_norm,
            pool_kv_plane,
            pool_sc_plane,
            freq,
            has_yarn,
            factor,
            low,
            high,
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
            eps,
            flags,
            src_plane,
        ] = listed(Self::NAME, arguments)?;
        Ok(AttnOverlapCompressArgs {
            projections: projections.read()?,
            norm: norm.read()?,
            wk: wk.read()?,
            k_norm: k_norm.read()?,
            rotation: Rotation::from_arguments([freq, has_yarn, factor, low, high])?,
            src_plane: src_plane.write()?,
            pool_kv_plane: pool_kv_plane.read()?,
            pool_sc_plane: pool_sc_plane.read()?,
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
            eps: eps.float()?,
            flags: flags.integer()?,
        })
    }
}

struct AttnOverlapCompressKernel;

impl Kernel<AttnOverlapCompress> for AttnOverlapCompressKernel {
    fn launch(&self, a: AttnOverlapCompressArgs<'_>) -> Result<()> {
        let tokens = a.projections.len();
        if tokens == 0 {
            return Ok(());
        }
        let requests = a.place.offsets.len() - 1;
        let width = a.src_plane.width();
        let pitch = a.place.tables.width();
        let page_size = a.src_plane.shape()[1];
        let page_stride = page_stride(a.src_plane)?;
        let (factor, low, high) = a.rotation.yarn.unwrap_or((1.0, 0.0, 1.0));
        let mode = usize::from(a.source.ratio == 2) | (usize::from(a.rotation.yarn.is_some()) << 1);
        let mut args: [Arg<'_>; 27] = [
            Arg::Read(a.projections),
            Arg::Read(a.norm),
            Arg::Read(a.wk),
            Arg::Read(a.k_norm),
            Arg::Read(a.rotation.freq),
            Arg::Read(a.pool_kv_plane),
            Arg::Read(a.pool_sc_plane),
            Arg::Read(a.place.tables),
            Arg::Read(a.place.slots),
            Arg::Read(a.place.positions),
            Arg::Read(a.place.offsets),
            Arg::Write(&mut *a.src_plane),
            Arg::from(requests),
            Arg::from(tokens),
            Arg::from(width),
            Arg::from(pitch),
            Arg::from(page_size),
            Arg::from(a.source.entry_off),
            Arg::from(a.source.key_off),
            Arg::from(mode),
            Arg::from(page_stride),
            Arg::from(a.eps),
            Arg::from(factor),
            Arg::from(low),
            Arg::from(high),
            Arg::from(1i64),
            Arg::from(a.flags),
        ];
        launch_attn_overlap(&mut args)
    }
}

operator! {
    /// Non-TMEM block-max full top-k selector overlapped on `attn_aux`.
    AttnOverlapSelectTopkFullBlkmax, AttnOverlapSelectTopkFullBlkmaxArgs = "attn_overlap_select_topk_full_blkmax" {
        scores: read,
        blk_max: read,
        slots: read,
        positions: read,
        out: write,
        q_count: integer,
        q_offset: integer,
        out_offset: integer,
        capacity: integer,
        max_blocks: integer,
        ratio: integer,
        topk: integer,
        flags: integer,
    }
}

struct AttnOverlapSelectTopkFullBlkmaxKernel;

impl Kernel<AttnOverlapSelectTopkFullBlkmax> for AttnOverlapSelectTopkFullBlkmaxKernel {
    fn launch(&self, a: AttnOverlapSelectTopkFullBlkmaxArgs<'_>) -> Result<()> {
        if a.q_count == 0 {
            return Ok(());
        }
        let mut args: [Arg<'_>; 27] = [
            Arg::Read(a.scores),
            Arg::Read(a.blk_max),
            Arg::Read(a.slots),
            Arg::Read(a.positions),
            Arg::from(0i64),
            Arg::from(0i64),
            Arg::from(0i64),
            Arg::from(0i64),
            Arg::from(0i64),
            Arg::from(0i64),
            Arg::from(0i64),
            Arg::Write(&mut *a.out),
            Arg::from(a.q_count),
            Arg::from(a.q_offset),
            Arg::from(a.out_offset),
            Arg::from(a.capacity),
            Arg::from(a.max_blocks),
            Arg::from(a.ratio),
            Arg::from(a.topk),
            Arg::from(0i64),
            Arg::from(0i64),
            Arg::from(0.0f32),
            Arg::from(0.0f32),
            Arg::from(0.0f32),
            Arg::from(0.0f32),
            Arg::from(2i64),
            Arg::from(a.flags),
        ];
        launch_attn_overlap(&mut args)
    }
}

operator! {
    /// Non-TMEM candidate top-k selector (`REG512`) overlapped on `attn_aux`.
    AttnOverlapSelectTopkCandidates, AttnOverlapSelectTopkCandidatesArgs = "attn_overlap_select_topk_candidates" {
        scores: read,
        candidates: read,
        slots: read,
        positions: read,
        out: write,
        q_count: integer,
        q_offset: integer,
        capacity: integer,
        ratio: integer,
        topk: integer,
        cblock: integer,
        topk_blocks: integer,
        flags: integer,
    }
}

struct AttnOverlapSelectTopkCandidatesKernel;

impl Kernel<AttnOverlapSelectTopkCandidates> for AttnOverlapSelectTopkCandidatesKernel {
    fn launch(&self, a: AttnOverlapSelectTopkCandidatesArgs<'_>) -> Result<()> {
        if a.q_count == 0 {
            return Ok(());
        }
        let mut args: [Arg<'_>; 27] = [
            Arg::Read(a.scores),
            Arg::Read(a.candidates),
            Arg::Read(a.slots),
            Arg::Read(a.positions),
            Arg::from(0i64),
            Arg::from(0i64),
            Arg::from(0i64),
            Arg::from(0i64),
            Arg::from(0i64),
            Arg::from(0i64),
            Arg::from(0i64),
            Arg::Write(&mut *a.out),
            Arg::from(a.q_count),
            Arg::from(a.q_offset),
            Arg::from(a.capacity),
            Arg::from(a.ratio),
            Arg::from(a.topk),
            Arg::from(a.cblock),
            Arg::from(a.topk_blocks),
            Arg::from(0i64),
            Arg::from(0i64),
            Arg::from(0.0f32),
            Arg::from(0.0f32),
            Arg::from(0.0f32),
            Arg::from(0.0f32),
            Arg::from(3i64),
            Arg::from(a.flags),
        ];
        launch_attn_overlap(&mut args)
    }
}

operator! {
    /// Non-TMEM layer-20 candidate block selector overlapped on `attn_aux`.
    AttnOverlapSelectCandidateBlocksBlkmax, AttnOverlapSelectCandidateBlocksBlkmaxArgs = "attn_overlap_select_candidate_blocks_blkmax" {
        blk_max: read,
        slots: read,
        positions: read,
        out: write,
        q_count: integer,
        q_offset: integer,
        out_offset: integer,
        capacity: integer,
        max_blocks: integer,
        ratio: integer,
        cblock: integer,
        topk_blocks: integer,
        flags: integer,
    }
}

struct AttnOverlapSelectCandidateBlocksBlkmaxKernel;

impl Kernel<AttnOverlapSelectCandidateBlocksBlkmax>
    for AttnOverlapSelectCandidateBlocksBlkmaxKernel
{
    fn launch(&self, a: AttnOverlapSelectCandidateBlocksBlkmaxArgs<'_>) -> Result<()> {
        if a.q_count == 0 {
            return Ok(());
        }
        let mut args: [Arg<'_>; 27] = [
            Arg::Read(a.blk_max),
            Arg::Read(a.slots),
            Arg::Read(a.positions),
            Arg::from(0i64),
            Arg::from(0i64),
            Arg::from(0i64),
            Arg::from(0i64),
            Arg::from(0i64),
            Arg::from(0i64),
            Arg::from(0i64),
            Arg::from(0i64),
            Arg::Write(&mut *a.out),
            Arg::from(a.q_count),
            Arg::from(a.q_offset),
            Arg::from(a.out_offset),
            Arg::from(a.capacity),
            Arg::from(a.max_blocks),
            Arg::from(a.ratio),
            Arg::from(a.cblock),
            Arg::from(a.topk_blocks),
            Arg::from(0i64),
            Arg::from(0.0f32),
            Arg::from(0.0f32),
            Arg::from(0.0f32),
            Arg::from(0.0f32),
            Arg::from(4i64),
            Arg::from(a.flags),
        ];
        launch_attn_overlap(&mut args)
    }
}

operator! {
    /// Joins `main_stream` after pending `attn_aux` work while keeping aux-read (`keep_r0`,
    /// `keep_r1`) and aux-written (`keep_w0`) temporary buffers live in the IR graph so the
    /// temporary allocator cannot alias them while `attn_aux` is active.
    AttnOverlapJoin, AttnOverlapJoinArgs = "attn_overlap_join" {
        keep_r0: read,
        keep_r1: read,
        keep_w0: write,
    }
}

struct AttnOverlapJoinKernel;

impl Kernel<AttnOverlapJoin> for AttnOverlapJoinKernel {
    fn launch(&self, a: AttnOverlapJoinArgs<'_>) -> Result<()> {
        let mut args: [Arg<'_>; 27] = [
            Arg::Read(a.keep_r0),
            Arg::Read(a.keep_r1),
            Arg::from(0i64),
            Arg::from(0i64),
            Arg::from(0i64),
            Arg::from(0i64),
            Arg::from(0i64),
            Arg::from(0i64),
            Arg::from(0i64),
            Arg::from(0i64),
            Arg::from(0i64),
            Arg::Write(&mut *a.keep_w0),
            Arg::from(0i64),
            Arg::from(0i64),
            Arg::from(0i64),
            Arg::from(0i64),
            Arg::from(0i64),
            Arg::from(0i64),
            Arg::from(0i64),
            Arg::from(0i64),
            Arg::from(0i64),
            Arg::from(0.0f32),
            Arg::from(0.0f32),
            Arg::from(0.0f32),
            Arg::from(0.0f32),
            Arg::from(5i64),
            Arg::from(0i64),
        ];
        launch_attn_overlap(&mut args)
    }
}

pub(super) fn register() {
    register::kernel::<AttnOverlapWeightsProj>("", AttnOverlapWeightsProjKernel);
    register::kernel::<AttnOverlapCompress>("", AttnOverlapCompressKernel);
    register::kernel::<AttnOverlapSelectTopkFullBlkmax>("", AttnOverlapSelectTopkFullBlkmaxKernel);
    register::kernel::<AttnOverlapSelectTopkCandidates>("", AttnOverlapSelectTopkCandidatesKernel);
    register::kernel::<AttnOverlapSelectCandidateBlocksBlkmax>(
        "",
        AttnOverlapSelectCandidateBlocksBlkmaxKernel,
    );
    register::kernel::<AttnOverlapJoin>("", AttnOverlapJoinKernel);
}

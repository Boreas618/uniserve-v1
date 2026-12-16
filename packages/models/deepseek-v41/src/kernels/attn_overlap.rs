//! Blackwell `sm_100a` non-TMEM attention operations a layer runs beside its forward:
//! - [`AttnOverlapWeightsProj`] / [`start_weights_proj`]: non-TMEM BF16 warp-MMA
//!   `indexer.weights_proj` projection replacing non-PDL cuBLASLt `Gemm`, on the forward's stream
//!   or started beside it.
//! - [`start_compress`]: non-TMEM KV compression (`NVFP4` entry + `MXFP4` index key) started
//!   beside `SliceSwizzledScales + indexer.wq_b + RopeHeadsIndex`.
//! - [`start_select_topk_full_blkmax`], [`start_select_topk_candidates`] and
//!   [`start_select_candidate_blocks_blkmax`]: non-TMEM 512-thread radix top-k selectors started
//!   beside the forward's `Attention::wq_b` and `lamport_all_gather_i32`.
//!
//! A started operation (`hlse::compute::start`) runs on the forward's branch stream after
//! everything the forward issued so far; the returned [`Started`] holds the tensors it reads and
//! writes until the caller waits for it (`Started::wait`) before reading its output.

use hlse::compute::{self, Arg, Grid, Source, Started};
use hlse::kernel::Kernel;
use hlse::tensor::Tensor;
use hlse::{Result, register};

use super::kv::{KvPlacement, SourceRows, page_stride};
use super::rope::Rotation;

/// Self-authored Blackwell `sm_100a` native non-TMEM attention overlap library.
const ATTN_OVERLAP_SM100: Source = Source::Cuda {
    files: &[
        hlse::kernel_file!("attn_overlap_sm100_build.py", "attn_overlap_sm100_build.py"),
        hlse::kernel_file!("attn_overlap_sm100.cu", "attn_overlap_sm100.cu"),
        hlse::kernel_file!("device_state.cuh", "device_state.cuh"),
        hlse::kernel_file!("overlap_launch.cuh", "overlap_launch.cuh"),
    ],
    module: "attn_overlap_sm100_build",
};

/// The module's call (`hlse_attn_overlap_call`): 11 read pointers, 1 written pointer, 9
/// integers, 4 floats and the op.
type Call<'a> = [Arg<'a>; 26];

/// Launches one op of the module on the forward's stream.
fn launch_attn_overlap(args: &mut Call<'_>) -> Result<()> {
    let module = compute::module(ATTN_OVERLAP_SM100, &[])?;
    compute::launch(&module, Grid::linear(1), args)
}

/// Starts one op of the module beside the forward.
fn start_attn_overlap(args: Call<'_>) -> Result<Started<'_>> {
    let module = compute::module(ATTN_OVERLAP_SM100, &[])?;
    compute::start(&module, Grid::linear(1), args.into())
}

operator! {
    /// Non-TMEM BF16 warp-MMA `out = bf16(x @ weight^T)` (`indexer.weights_proj`) on the
    /// forward's stream; [`start_weights_proj`] starts it beside the forward instead.
    AttnOverlapWeightsProj, AttnOverlapWeightsProjArgs = "attn_overlap_weights_proj" {
        x: read,
        weight: read,
        out: write,
    }
}

/// The `indexer.weights_proj` call of `x` `[rows, depth]` and `weight` `[cols, depth]` into `out`.
fn weights_proj_call<'a>(x: &'a Tensor, weight: &'a Tensor, out: &'a mut Tensor) -> Call<'a> {
    let (rows, depth) = (x.len(), x.width());
    let cols = weight.len();
    [
        Arg::Read(x),
        Arg::Read(weight),
        Arg::from(0i64),
        Arg::from(0i64),
        Arg::from(0i64),
        Arg::from(0i64),
        Arg::from(0i64),
        Arg::from(0i64),
        Arg::from(0i64),
        Arg::from(0i64),
        Arg::from(0i64),
        Arg::Write(out),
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
    ]
}

struct AttnOverlapWeightsProjKernel;

impl Kernel<AttnOverlapWeightsProj> for AttnOverlapWeightsProjKernel {
    fn launch(&self, a: AttnOverlapWeightsProjArgs<'_>) -> Result<()> {
        if a.x.is_empty() || a.weight.is_empty() {
            return Ok(());
        }
        launch_attn_overlap(&mut weights_proj_call(a.x, a.weight, a.out))
    }
}

/// Starts [`AttnOverlapWeightsProj`] beside the forward: `out` is readable after the returned
/// launch is waited for. `None` for no rows.
pub fn start_weights_proj<'a>(
    x: &'a Tensor,
    weight: &'a Tensor,
    out: &'a mut Tensor,
) -> Result<Option<Started<'a>>> {
    if x.is_empty() || weight.is_empty() {
        return Ok(None);
    }
    start_attn_overlap(weights_proj_call(x, weight, out)).map(Some)
}

/// The arguments of [`start_compress`].
pub struct AttnOverlapCompressArgs<'a> {
    pub projections: &'a Tensor,
    pub norm: &'a Tensor,
    pub wk: &'a Tensor,
    pub k_norm: &'a Tensor,
    pub rotation: Rotation<'a>,
    pub src_plane: &'a mut Tensor,
    pub pool_kv_plane: &'a Tensor,
    pub pool_sc_plane: &'a Tensor,
    pub place: KvPlacement<'a>,
    pub source: SourceRows,
    pub eps: f32,
}

/// Starts the non-TMEM KV compression (`compress_aux_sm100`) beside the forward: the entries and
/// index keys it writes into `src_plane` are readable after the returned launch is waited for.
/// `None` for no tokens.
pub fn start_compress(a: AttnOverlapCompressArgs<'_>) -> Result<Option<Started<'_>>> {
    let tokens = a.projections.len();
    if tokens == 0 {
        return Ok(None);
    }
    let requests = a.place.offsets.len() - 1;
    let width = a.src_plane.width();
    let pitch = a.place.tables.width();
    let page_size = a.src_plane.shape()[1];
    let page_stride = page_stride(a.src_plane)?;
    let (factor, low, high) = a.rotation.yarn.unwrap_or((1.0, 0.0, 1.0));
    let mode = usize::from(a.source.ratio == 2) | (usize::from(a.rotation.yarn.is_some()) << 1);
    let args: Call<'_> = [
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
        Arg::Write(a.src_plane),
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
    ];
    start_attn_overlap(args).map(Some)
}

/// The arguments of [`start_select_topk_full_blkmax`].
pub struct AttnOverlapSelectTopkFullBlockMaxArgs<'a> {
    pub scores: &'a Tensor,
    pub blk_max: &'a Tensor,
    pub slots: &'a Tensor,
    pub positions: &'a Tensor,
    pub out: &'a mut Tensor,
    pub q_count: usize,
    pub q_offset: usize,
    pub out_offset: usize,
    pub capacity: usize,
    pub max_blocks: usize,
    pub ratio: usize,
    pub topk: usize,
}

fn select_topk_full_blkmax_call(a: AttnOverlapSelectTopkFullBlockMaxArgs<'_>) -> Call<'_> {
    [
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
        Arg::Write(a.out),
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
    ]
}

/// Launches the non-TMEM block-max full top-k selector directly on the forward's stream.
pub fn launch_select_topk_full_blkmax(a: AttnOverlapSelectTopkFullBlockMaxArgs<'_>) -> Result<()> {
    if a.q_count == 0 {
        return Ok(());
    }
    launch_attn_overlap(&mut select_topk_full_blkmax_call(a))
}

/// Starts the non-TMEM block-max full top-k selector beside the forward. `None` for no queries.
pub fn start_select_topk_full_blkmax(
    a: AttnOverlapSelectTopkFullBlockMaxArgs<'_>,
) -> Result<Option<Started<'_>>> {
    if a.q_count == 0 {
        return Ok(None);
    }
    start_attn_overlap(select_topk_full_blkmax_call(a)).map(Some)
}

/// The arguments of [`start_select_topk_candidates`].
pub struct AttnOverlapSelectTopkCandidatesArgs<'a> {
    pub scores: &'a Tensor,
    pub candidates: &'a Tensor,
    pub slots: &'a Tensor,
    pub positions: &'a Tensor,
    pub out: &'a mut Tensor,
    pub q_count: usize,
    pub q_offset: usize,
    pub capacity: usize,
    pub ratio: usize,
    pub topk: usize,
    pub cblock: usize,
    pub topk_blocks: usize,
}

fn select_topk_candidates_call(a: AttnOverlapSelectTopkCandidatesArgs<'_>) -> Call<'_> {
    [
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
        Arg::Write(a.out),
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
    ]
}

/// Launches the non-TMEM candidate top-k selector (`REG512`) directly on the forward's stream.
pub fn launch_select_topk_candidates(a: AttnOverlapSelectTopkCandidatesArgs<'_>) -> Result<()> {
    if a.q_count == 0 {
        return Ok(());
    }
    launch_attn_overlap(&mut select_topk_candidates_call(a))
}

/// Starts the non-TMEM candidate top-k selector (`REG512`) beside the forward. `None` for no
/// queries.
pub fn start_select_topk_candidates(
    a: AttnOverlapSelectTopkCandidatesArgs<'_>,
) -> Result<Option<Started<'_>>> {
    if a.q_count == 0 {
        return Ok(None);
    }
    start_attn_overlap(select_topk_candidates_call(a)).map(Some)
}

/// The arguments of [`start_select_candidate_blocks_blkmax`].
pub struct AttnOverlapSelectCandidateBlocksBlockMaxArgs<'a> {
    pub blk_max: &'a Tensor,
    pub slots: &'a Tensor,
    pub positions: &'a Tensor,
    pub out: &'a mut Tensor,
    pub q_count: usize,
    pub q_offset: usize,
    pub out_offset: usize,
    pub capacity: usize,
    pub max_blocks: usize,
    pub ratio: usize,
    pub cblock: usize,
    pub topk_blocks: usize,
}

/// Starts the non-TMEM layer-20 candidate block selector beside the forward. `None` for no
/// queries.
pub fn start_select_candidate_blocks_blkmax(
    a: AttnOverlapSelectCandidateBlocksBlockMaxArgs<'_>,
) -> Result<Option<Started<'_>>> {
    if a.q_count == 0 {
        return Ok(None);
    }
    let args: Call<'_> = [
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
        Arg::Write(a.out),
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
    ];
    start_attn_overlap(args).map(Some)
}

pub(super) fn register() {
    register::kernel::<AttnOverlapWeightsProj>("", AttnOverlapWeightsProjKernel);
}

//! DSpark 3-layer speculative drafter and distributed local-top-1 argmax kernels.

use evoserve::compute::{self, Arg, Grid, Source, Value};
use evoserve::kernel::Kernel;
use evoserve::{Result, register};

use super::kv::page_stride;
use super::{ATTEND_SM100, Param, launch, warps};

/// Blackwell `sm_100a` CUDA C++ DSpark distributed local-top-1 argmax kernels (`Source::Cuda`).
const DSPARK_CUDA: Source = Source::Cuda {
    files: &[
        evoserve::kernel_file!("dspark_cuda.cu", "dspark_cuda.cu"),
        evoserve::kernel_file!("dspark_cuda_build.py", "dspark_cuda_build.py"),
    ],
    module: "dspark_cuda_build",
};

operator! {
    /// Concatenates mean-across-HC streams of three target layers into `[tokens, 3 * dim]` BF16.
    StreamMeanCat, StreamMeanCatArgs = "stream_mean_cat" {
        h0: read,
        h1: read,
        h2: read,
        out: write,
    }
}

struct StreamMeanCatKernel;

impl Kernel<StreamMeanCat> for StreamMeanCatKernel {
    fn launch(&self, a: StreamMeanCatArgs<'_>) -> Result<()> {
        let shape = a.h0.shape();
        let (tokens, hc, dim) = (shape[0], shape[1], shape[2]);
        if tokens == 0 {
            return Ok(());
        }
        launch(
            "stream_mean_cat",
            vec![
                Param::Read("h0_ptr", a.h0),
                Param::Read("h1_ptr", a.h1),
                Param::Read("h2_ptr", a.h2),
                Param::Write("out_ptr", a.out),
                Param::Int("dim", dim),
            ],
            &[
                ("HC", Value::from(hc)),
                ("BLOCK", Value::Integer(1024)),
                warps(4),
            ],
            [tokens, dim.div_ceil(1024), 1],
        )
    }
}

operator! {
    /// Norms, RoPE-rotates, MXFP8-quantizes and writes DSpark context KV at `slots` in `plane`.
    DsparkWriteContext, DsparkWriteContextArgs = "dspark_write_context" {
        kv: read,
        kv_norm: read,
        positions: read,
        freq: read,
        slots: read,
        plane: write,
        stage_off: integer,
        eps: float,
    }
}

struct DsparkWriteContextKernel;

impl Kernel<DsparkWriteContext> for DsparkWriteContextKernel {
    fn launch(&self, a: DsparkWriteContextArgs<'_>) -> Result<()> {
        let (tokens, dim) = (a.kv.len(), a.kv.width());
        if tokens == 0 {
            return Ok(());
        }
        let width = a.plane.width();
        let page = a.plane.shape()[1];
        let page_stride = page_stride(a.plane)?;
        let rope = 2 * a.freq.len();
        launch(
            "dspark_write_context",
            vec![
                Param::Read("kv_ptr", a.kv),
                Param::Read("kv_norm_ptr", a.kv_norm),
                Param::Read("positions_ptr", a.positions),
                Param::Read("freq_ptr", a.freq),
                Param::Read("slots_ptr", a.slots),
                Param::Write("plane_ptr", a.plane),
                Param::Int("width", width),
                Param::Int("page_stride", page_stride),
                Param::Int("stage_off", a.stage_off),
                Param::Float("eps", a.eps),
            ],
            &[
                ("DIM", Value::from(dim)),
                ("ROPE", Value::from(rope)),
                ("PAGE", Value::from(page)),
                warps(4),
            ],
            [tokens, 1, 1],
        )
    }
}

operator! {
    /// Builds DSpark block inputs `[anchor, noise, ..., noise]` and positions for each request.
    DsparkBuildBlock, DsparkBuildBlockArgs = "dspark_build_block" {
        ids: read,
        positions: read,
        last: read,
        anchor_ids: write,
        anchor_pos: write,
        block_ids: write,
        block_pos: write,
        noise_id: integer,
        drafts: integer,
    }
}

struct DsparkBuildBlockKernel;

impl Kernel<DsparkBuildBlock> for DsparkBuildBlockKernel {
    fn launch(&self, a: DsparkBuildBlockArgs<'_>) -> Result<()> {
        let rows = a.last.len();
        if rows == 0 {
            return Ok(());
        }
        launch(
            "dspark_build_block",
            vec![
                Param::Read("ids_ptr", a.ids),
                Param::Read("positions_ptr", a.positions),
                Param::Read("last_ptr", a.last),
                Param::Write("anchor_ids_ptr", a.anchor_ids),
                Param::Write("anchor_pos_ptr", a.anchor_pos),
                Param::Write("block_ids_ptr", a.block_ids),
                Param::Write("block_pos_ptr", a.block_pos),
                Param::Int("rows", rows),
                Param::Int("noise_id", a.noise_id),
            ],
            &[("D", Value::from(a.drafts)), warps(1)],
            [rows, 1, 1],
        )
    }
}

operator! {
    /// DSpark non-causal block attention over sliding window in `draft_plane` + `D` block keys.
    DsparkAttend, DsparkAttendArgs = "dspark_attend" {
        query: read,
        block_k_codes: read,
        block_k_scales: read,
        draft_plane: read,
        tables: read,
        anchor_pos: read,
        sink: read,
        out: write,
        stage_off: integer,
        window: integer,
        drafts: integer,
        scale: float,
    }
}

struct DsparkAttendKernel;

impl Kernel<DsparkAttend> for DsparkAttendKernel {
    fn launch(&self, a: DsparkAttendArgs<'_>) -> Result<()> {
        let shape = a.query.shape();
        let (tokens, heads, dim) = (shape[0], shape[1], shape[2]);
        if tokens == 0 {
            return Ok(());
        }
        let group = heads.min(16);
        let width = a.draft_plane.width();
        let page = a.draft_plane.shape()[1];
        let pitch = a.tables.width();
        launch(
            "dspark_attend",
            vec![
                Param::Read("q_ptr", a.query),
                Param::Read("block_k_codes_ptr", a.block_k_codes),
                Param::Read("block_k_scales_ptr", a.block_k_scales),
                Param::Read("draft_plane_ptr", a.draft_plane),
                Param::Read("tables_ptr", a.tables),
                Param::Read("anchor_pos_ptr", a.anchor_pos),
                Param::Read("sink_ptr", a.sink),
                Param::Write("out_ptr", a.out),
                Param::Int("width", width),
                Param::Int("pitch", pitch),
                Param::Int("page_stride", page_stride(a.draft_plane)?),
                Param::Int("stage_off", a.stage_off),
                Param::Float("scale", a.scale),
            ],
            &[
                ("D", Value::from(a.drafts)),
                ("HEADS", Value::from(heads)),
                ("GROUP", Value::from(group)),
                ("DIM", Value::from(dim)),
                ("WINDOW", Value::from(a.window)),
                ("BLOCK", Value::Integer(32)),
                ("PAGE", Value::from(page)),
                warps(4),
                ("num_stages", Value::Integer(2)),
            ],
            [tokens, heads / group, 1],
        )
    }
}

operator! {
    /// Blackwell `sm_100a` `tcgen05` fused DSpark non-causal block attention + inverse partial
    /// RoPE + per-32 MXFP8 quantization (`dspark_attend_inv_quant_sm100`), replacing Triton
    /// `dspark_attend` + `rope_heads_inv_quant` with one 4-warp `tcgen05` FP16-MMA launch.
    DsparkAttendInvQuant, DsparkAttendInvQuantArgs = "dspark_attend_inv_quant" {
        query: read,
        block_k_codes: read,
        block_k_scales: read,
        draft_plane: read,
        tables: read,
        anchor_pos: read,
        block_pos: read,
        sink: read,
        freq: read,
        codes: write,
        scales: write,
        stage_off: integer,
        window: integer,
        drafts: integer,
        scale: float,
    }
}

struct DsparkAttendInvQuantKernel;

impl Kernel<DsparkAttendInvQuant> for DsparkAttendInvQuantKernel {
    fn launch(&self, a: DsparkAttendInvQuantArgs<'_>) -> Result<()> {
        let shape = a.query.shape();
        let (tokens, heads, dim) = (shape[0], shape[1], shape[2]);
        if tokens == 0 {
            return Ok(());
        }
        let requests = a.anchor_pos.len();
        let width = a.draft_plane.width();
        let page = a.draft_plane.shape()[1];
        let pitch = a.tables.width();
        let page_stride = page_stride(a.draft_plane)?;
        let module = compute::module(
            ATTEND_SM100,
            &[
                ("kernel", Value::Text("dspark_attend_inv_quant_cuda")),
                ("HEADS", Value::from(heads)),
                ("DIM", Value::from(dim)),
                ("WINDOW", Value::from(a.window)),
                ("PAGE", Value::from(page)),
            ],
        )?;
        let mut args = vec![
            Arg::Read(a.query),
            Arg::Read(a.block_k_codes),
            Arg::Read(a.block_k_scales),
            Arg::Read(a.draft_plane),
            Arg::Read(a.tables),
            Arg::Read(a.anchor_pos),
            Arg::Read(a.block_pos),
            Arg::Read(a.sink),
            Arg::Read(a.freq),
            Arg::Write(a.codes),
            Arg::Write(a.scales),
            Arg::from(requests),
            Arg::from(heads),
            Arg::from(width),
            Arg::from(pitch),
            Arg::from(page_stride),
            Arg::from(a.stage_off),
            Arg::from(page),
            Arg::from(a.window),
            Arg::from(a.drafts),
            Arg::from(a.scale),
        ];
        compute::launch(
            &module,
            Grid {
                blocks: [tokens, heads / 16, 1],
            },
            &mut args,
        )
    }
}

operator! {
    /// Rank-local top-1 `(max_val_bits, global_idx)` over sharded `local_base + local_mk`.
    DsparkLocalArgmax, DsparkLocalArgmaxArgs = "dspark_local_argmax" {
        local_base: read,
        local_mk: read,
        out_best: write,
        valid_cols: integer,
        rank_base: integer,
        step: integer,
        drafts: integer,
    }
}

struct DsparkLocalArgmaxKernel;

impl Kernel<DsparkLocalArgmax> for DsparkLocalArgmaxKernel {
    fn launch(&self, a: DsparkLocalArgmaxArgs<'_>) -> Result<()> {
        let rows = a.local_mk.len();
        let shard_stride = a.local_mk.width();
        if rows == 0 {
            return Ok(());
        }
        let module = compute::module(
            DSPARK_CUDA,
            &[("KERNEL", Value::Text("dsv41_dspark_local_argmax"))],
        )?;
        let mut args = vec![
            Arg::Read(a.local_base),
            Arg::Read(a.local_mk),
            Arg::Write(a.out_best),
            Arg::from(shard_stride),
            Arg::from(a.valid_cols),
            Arg::from(a.rank_base),
            Arg::from(a.step),
            Arg::from(a.drafts),
        ];
        compute::launch(&module, Grid::linear(rows), &mut args)
    }
}

operator! {
    /// Reduces rank-major `[ranks, rows, 2]` I32 `(val_bits, global_idx)` to `[rows]` U32 tokens.
    DsparkReduceArgmax, DsparkReduceArgmaxArgs = "dspark_reduce_argmax" {
        all_best: read,
        out_tok: write,
        ranks: integer,
        vocab: integer,
    }
}

struct DsparkReduceArgmaxKernel;

impl Kernel<DsparkReduceArgmax> for DsparkReduceArgmaxKernel {
    fn launch(&self, a: DsparkReduceArgmaxArgs<'_>) -> Result<()> {
        let rows = a.out_tok.len();
        if rows == 0 {
            return Ok(());
        }
        let module = compute::module(
            DSPARK_CUDA,
            &[("KERNEL", Value::Text("dsv41_dspark_reduce_argmax"))],
        )?;
        let mut args = vec![
            Arg::Read(a.all_best),
            Arg::Write(a.out_tok),
            Arg::from(rows),
            Arg::from(a.ranks),
            Arg::from(a.vocab),
        ];
        compute::launch(&module, Grid::linear(rows.div_ceil(32)), &mut args)
    }
}

operator! {
    /// Packs remaining drafts `(d1, d2)` into row `last[r]` of BF16 `carry`.
    DsparkPackDrafts, DsparkPackDraftsArgs = "dspark_pack_drafts" {
        d1: read,
        d2: read,
        last: read,
        carry: write,
    }
}

struct DsparkPackDraftsKernel;

impl Kernel<DsparkPackDrafts> for DsparkPackDraftsKernel {
    fn launch(&self, a: DsparkPackDraftsArgs<'_>) -> Result<()> {
        let rows = a.last.len();
        if rows == 0 {
            return Ok(());
        }
        let hidden_bf16 = a.carry.width();
        launch(
            "dspark_pack_drafts",
            vec![
                Param::Read("d1_ptr", a.d1),
                Param::Read("d2_ptr", a.d2),
                Param::Read("last_ptr", a.last),
                Param::Write("carry_ptr", a.carry),
                Param::Int("rows", rows),
                Param::Int("hidden_bf16", hidden_bf16),
            ],
            &[warps(1)],
            [rows, 1, 1],
        )
    }
}

operator! {
    /// Pops next packed draft from `carry_in[r, 0]` and shifts `carry_in[r, 1]` to `carry_out[r, 0]`.
    DsparkPopDraft, DsparkPopDraftArgs = "dspark_pop_draft" {
        carry_in: read,
        out_token: write,
        carry_out: write,
    }
}

struct DsparkPopDraftKernel;

impl Kernel<DsparkPopDraft> for DsparkPopDraftKernel {
    fn launch(&self, a: DsparkPopDraftArgs<'_>) -> Result<()> {
        let rows = a.carry_in.len();
        if rows == 0 {
            return Ok(());
        }
        let hidden_bf16 = a.carry_in.width();
        launch(
            "dspark_pop_draft",
            vec![
                Param::Read("carry_in_ptr", a.carry_in),
                Param::Write("out_token_ptr", a.out_token),
                Param::Write("carry_out_ptr", a.carry_out),
                Param::Int("rows", rows),
                Param::Int("hidden_bf16", hidden_bf16),
            ],
            &[warps(1)],
            [rows, 1, 1],
        )
    }
}

operator! {
    /// Computes each TP rank's exact local `(max_val_bits, global_idx)` over a single FP32 logit
    /// shard `[rows, shard_stride]` for pure-greedy distributed argmax (8 B/row all-gather).
    LocalArgmax, LocalArgmaxArgs = "local_argmax_f32" {
        local_logits: read,
        out_best: write,
        valid_cols: integer,
        rank_base: integer,
    }
}

struct LocalArgmaxKernel;

impl Kernel<LocalArgmax> for LocalArgmaxKernel {
    fn launch(&self, a: LocalArgmaxArgs<'_>) -> Result<()> {
        let rows = a.out_best.len();
        if rows == 0 {
            return Ok(());
        }
        let shard_stride = a.local_logits.width();
        let module = compute::module(
            DSPARK_CUDA,
            &[("KERNEL", Value::Text("dsv41_local_argmax_f32"))],
        )?;
        let mut args = vec![
            Arg::Read(a.local_logits),
            Arg::Write(a.out_best),
            Arg::from(shard_stride),
            Arg::from(a.valid_cols),
            Arg::from(a.rank_base),
        ];
        compute::launch(&module, Grid::linear(rows), &mut args)
    }
}

pub(super) fn register() {
    register::kernel::<StreamMeanCat>("", StreamMeanCatKernel);
    register::kernel::<DsparkWriteContext>("", DsparkWriteContextKernel);
    register::kernel::<DsparkBuildBlock>("", DsparkBuildBlockKernel);
    register::kernel::<DsparkAttend>("", DsparkAttendKernel);
    register::kernel::<DsparkAttendInvQuant>("", DsparkAttendInvQuantKernel);
    register::kernel::<DsparkLocalArgmax>("", DsparkLocalArgmaxKernel);
    register::kernel::<DsparkReduceArgmax>("", DsparkReduceArgmaxKernel);
    register::kernel::<DsparkPackDrafts>("", DsparkPackDraftsKernel);
    register::kernel::<DsparkPopDraft>("", DsparkPopDraftKernel);
    register::kernel::<LocalArgmax>("", LocalArgmaxKernel);
}

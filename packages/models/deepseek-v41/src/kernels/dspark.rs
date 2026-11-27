//! DSpark 3-layer speculative drafter and distributed local-top-1 argmax kernels.

use layers::ops::{Gemm, GemmArgs, IndexSelect, IndexSelectArgs};
use evoserve::compute::{self, Arg, Constant, File, Grid, Source, Value};
use evoserve::kernel::{Kernel, call};
use evoserve::tensor::{DType, Tensor};
use evoserve::{Error, Result, register};

use super::kv::page_stride;
use super::{ATTEND_SM100, Param, device_sms, is_sm100, launch, warps};

const DSPARK_PROPOSE_FILES: &[File] =
    &[evoserve::kernel_file!("dspark_propose.py", "dspark_propose.py")];

const PREPARE_ENTRIES_TRITON: Source = Source::Triton {
    files: DSPARK_PROPOSE_FILES,
    module: "dspark_propose",
    kernel: "dspark_prepare_entries",
};

const PACK_PROPOSAL_TRITON: Source = Source::Triton {
    files: DSPARK_PROPOSE_FILES,
    module: "dspark_propose",
    kernel: "dspark_pack_proposal",
};

const U32_PTR: Value = Value::Type {
    name: "*u32",
    aligned: false,
};

const I32_PTR: Value = Value::Type {
    name: "*i32",
    aligned: false,
};

const I64_ARG: Value = Value::Type {
    name: "i64",
    aligned: false,
};

/// Blackwell `sm_100a` CUDA C++ DSpark drafter and distributed local-top-1 argmax kernels (`Source::Cuda`).
const DSPARK_CUDA: Source = Source::Cuda {
    files: &[
        evoserve::kernel_file!("dspark_cuda.cu", "dspark_cuda.cu"),
        evoserve::kernel_file!("dspark_cuda_build.py", "dspark_cuda_build.py"),
    ],
    module: "dspark_cuda_build",
};

/// Standalone zero-VRAM 2D-TMA `tcgen05` fused DSpark Markov local argmax native module (`1..=64`
/// rows, `K = 256` BF16 -> FP32), streaming immutable `markov_weight` via host-encoded `SW128` 2D
/// TMA with pre-`ACQBULK` tile-0 preload.
const DSPARK_MARKOV_SM100: Source = Source::Cuda {
    files: &[
        evoserve::kernel_file!("dspark_markov_sm100_build.py", "dspark_markov_sm100_build.py"),
        evoserve::kernel_file!("dspark_markov_sm100.cu", "dspark_markov_sm100.cu"),
    ],
    module: "dspark_markov_sm100_build",
};

/// Physical split-N factor for local vocab argmax: fills idle SMs when `rows <= sms / 4` while
/// avoiding a second reduction launch once `rows` already saturates HBM bandwidth (`rows >= 38`).
fn argmax_parts(rows: usize, valid_cols: usize) -> Result<usize> {
    if rows == 0 || valid_cols < 4096 {
        return Ok(1);
    }
    let sms = device_sms()?;
    let max_parts = (valid_cols / 1024).clamp(1, 16);
    let parts = (sms / rows).clamp(1, max_parts);
    Ok(if parts >= 4 { parts } else { 1 })
}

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
        if is_sm100()?
            && hc == 4
            && dim.is_multiple_of(8)
            && a.h0.dtype() == DType::Bf16
            && a.h1.dtype() == DType::Bf16
            && a.h2.dtype() == DType::Bf16
            && a.out.dtype() == DType::Bf16
        {
            let module = compute::module(
                DSPARK_CUDA,
                &[("KERNEL", Value::Text("dsv41_stream_mean_cat_sm100"))],
            )?;
            let mut args = vec![
                Arg::Read(a.h0),
                Arg::Read(a.h1),
                Arg::Read(a.h2),
                Arg::Write(a.out),
                Arg::from(dim),
            ];
            return compute::launch(
                &module,
                Grid {
                    blocks: [tokens, dim.div_ceil(1024), 1],
                },
                &mut args,
            );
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
        if is_sm100()?
            && dim == 512
            && rope == 64
            && a.kv.dtype() == DType::Bf16
            && a.kv_norm.dtype() == DType::Bf16
            && a.positions.dtype() == DType::I32
            && a.freq.dtype() == DType::F32
            && matches!(a.slots.dtype(), DType::I32 | DType::U32)
            && a.plane.dtype() == DType::Bf16
        {
            let slot_type = match a.slots.dtype() {
                DType::U32 => "*u32",
                _ => "*i32",
            };
            let module = compute::module(
                DSPARK_CUDA,
                &[
                    ("KERNEL", Value::Text("dsv41_dspark_write_context_sm100")),
                    ("SLOT_TYPE", Value::Text(slot_type)),
                ],
            )?;
            let mut args = vec![
                Arg::Read(a.kv),
                Arg::Read(a.kv_norm),
                Arg::Read(a.positions),
                Arg::Read(a.freq),
                Arg::Read(a.slots),
                Arg::Write(a.plane),
                Arg::from(width),
                Arg::from(page),
                Arg::from(page_stride),
                Arg::from(a.stage_off),
                Arg::from(a.eps),
            ];
            return compute::launch(&module, Grid::linear(tokens), &mut args);
        }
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
        if is_sm100()?
            && a.ids.dtype() == DType::U32
            && a.positions.dtype() == DType::I32
            && a.last.dtype() == DType::U32
            && a.anchor_ids.dtype() == DType::U32
            && a.anchor_pos.dtype() == DType::I32
            && a.block_ids.dtype() == DType::U32
            && a.block_pos.dtype() == DType::I32
        {
            let module = compute::module(
                DSPARK_CUDA,
                &[("KERNEL", Value::Text("dsv41_dspark_build_block_sm100"))],
            )?;
            let mut args = vec![
                Arg::Read(a.ids),
                Arg::Read(a.positions),
                Arg::Read(a.last),
                Arg::Write(a.anchor_ids),
                Arg::Write(a.anchor_pos),
                Arg::Write(a.block_ids),
                Arg::Write(a.block_pos),
                Arg::from(rows),
                Arg::from(a.noise_id),
                Arg::from(a.drafts),
            ];
            return compute::launch(&module, Grid::linear(rows.div_ceil(32)), &mut args);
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
        let parts = argmax_parts(rows, a.valid_cols)?;
        if parts > 1 {
            let mut partial = Tensor::temporary(&[rows, parts, 2], DType::I32);
            let part_mod = compute::module(
                DSPARK_CUDA,
                &[("KERNEL", Value::Text("dsv41_dspark_local_argmax_part"))],
            )?;
            let mut part_args = vec![
                Arg::Read(a.local_base),
                Arg::Read(a.local_mk),
                Arg::Write(&mut partial),
                Arg::from(shard_stride),
                Arg::from(a.valid_cols),
                Arg::from(a.rank_base),
                Arg::from(a.step),
                Arg::from(a.drafts),
                Arg::from(parts),
            ];
            compute::launch(
                &part_mod,
                Grid {
                    blocks: [rows, parts, 1],
                },
                &mut part_args,
            )?;
            let red_mod = compute::module(
                DSPARK_CUDA,
                &[("KERNEL", Value::Text("dsv41_argmax_reduce_parts"))],
            )?;
            let mut red_args = vec![
                Arg::Read(&partial),
                Arg::Write(a.out_best),
                Arg::from(parts),
            ];
            return compute::launch(&red_mod, Grid::linear(rows), &mut red_args);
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
        if is_sm100()?
            && a.d1.dtype() == DType::U32
            && a.d2.dtype() == DType::U32
            && a.last.dtype() == DType::U32
            && a.carry.dtype() == DType::Bf16
        {
            let module = compute::module(
                DSPARK_CUDA,
                &[("KERNEL", Value::Text("dsv41_dspark_pack_drafts_sm100"))],
            )?;
            let mut args = vec![
                Arg::Read(a.d1),
                Arg::Read(a.d2),
                Arg::Read(a.last),
                Arg::Write(a.carry),
                Arg::from(rows),
                Arg::from(hidden_bf16),
            ];
            return compute::launch(&module, Grid::linear(rows.div_ceil(32)), &mut args);
        }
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
        if is_sm100()?
            && a.carry_in.dtype() == DType::Bf16
            && a.out_token.dtype() == DType::U32
            && a.carry_out.dtype() == DType::Bf16
        {
            let module = compute::module(
                DSPARK_CUDA,
                &[("KERNEL", Value::Text("dsv41_dspark_pop_draft_sm100"))],
            )?;
            let mut args = vec![
                Arg::Read(a.carry_in),
                Arg::Write(a.out_token),
                Arg::Write(a.carry_out),
                Arg::from(rows),
                Arg::from(hidden_bf16),
            ];
            return compute::launch(&module, Grid::linear(rows.div_ceil(32)), &mut args);
        }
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
        let parts = argmax_parts(rows, a.valid_cols)?;
        if parts > 1 {
            let mut partial = Tensor::temporary(&[rows, parts, 2], DType::I32);
            let part_mod = compute::module(
                DSPARK_CUDA,
                &[("KERNEL", Value::Text("dsv41_local_argmax_f32_part"))],
            )?;
            let mut part_args = vec![
                Arg::Read(a.local_logits),
                Arg::Write(&mut partial),
                Arg::from(shard_stride),
                Arg::from(a.valid_cols),
                Arg::from(a.rank_base),
                Arg::from(parts),
            ];
            compute::launch(
                &part_mod,
                Grid {
                    blocks: [rows, parts, 1],
                },
                &mut part_args,
            )?;
            let red_mod = compute::module(
                DSPARK_CUDA,
                &[("KERNEL", Value::Text("dsv41_argmax_reduce_parts"))],
            )?;
            let mut red_args = vec![
                Arg::Read(&partial),
                Arg::Write(a.out_best),
                Arg::from(parts),
            ];
            return compute::launch(&red_mod, Grid::linear(rows), &mut red_args);
        }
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

operator! {
    /// Fused HC-4 stream mean across 3 target layers + direct per-32 MXFP8 quantization into
    /// `(codes [tokens, 3 * dim], scales [tokens, 3 * dim / 32])` for `main_proj`.
    StreamMeanCatQuant, StreamMeanCatQuantArgs = "stream_mean_cat_quant" {
        h0: read,
        h1: read,
        h2: read,
        codes: write,
        scales: write,
    }
}

struct StreamMeanCatQuantKernel;

impl Kernel<StreamMeanCatQuant> for StreamMeanCatQuantKernel {
    fn launch(&self, a: StreamMeanCatQuantArgs<'_>) -> Result<()> {
        let shape = a.h0.shape();
        let (tokens, hc, dim) = (shape[0], shape[1], shape[2]);
        if tokens == 0 {
            return Ok(());
        }
        let swizzle_scales = a.scales.shape().len() == 1;
        if swizzle_scales {
            let expected = tokens.next_multiple_of(128) * (3 * dim / 32).next_multiple_of(4);
            if a.scales.len() != expected {
                return Err(Error::new(format!(
                    "stream_mean_cat_quant 1D scales len {} != expected {expected}",
                    a.scales.len()
                )));
            }
        }
        if is_sm100()?
            && hc == 4
            && dim.is_multiple_of(32)
            && a.h0.dtype() == DType::Bf16
            && a.h1.dtype() == DType::Bf16
            && a.h2.dtype() == DType::Bf16
            && a.codes.dtype() == DType::Fp8
            && a.scales.dtype() == DType::U8
        {
            let module = compute::module(
                DSPARK_CUDA,
                &[
                    ("KERNEL", Value::Text("dsv41_stream_mean_cat_quant_sm100")),
                    ("SWIZZLE_SCALES", Value::Bool(swizzle_scales)),
                ],
            )?;
            let mut args = vec![
                Arg::Read(a.h0),
                Arg::Read(a.h1),
                Arg::Read(a.h2),
                Arg::Write(a.codes),
                Arg::Write(a.scales),
                Arg::from(dim),
            ];
            return compute::launch(
                &module,
                Grid {
                    blocks: [tokens, 3 * dim.div_ceil(1024), 1],
                },
                &mut args,
            );
        }
        if swizzle_scales {
            return Err(Error::new(
                "stream_mean_cat_quant 1D pre-swizzled scales requires sm_100a (hc=4, dim%32==0)",
            ));
        }
        let mut joined = Tensor::temporary(&[tokens, 3 * dim], DType::Bf16);
        call::<StreamMeanCat>(StreamMeanCatArgs {
            h0: a.h0,
            h1: a.h1,
            h2: a.h2,
            out: &mut joined,
        })?;
        call::<super::Quantize>(super::QuantizeArgs {
            x: &joined,
            codes: a.codes,
            scales: a.scales,
        })
    }
}

operator! {
    /// Fused 3-stage `DsparkWriteContext`: norms, RoPE-rotates, MXFP8-quantizes, and writes all
    /// 3 stages' context KV from the 3 retained stage `(kv, kv_norm)` buffers in one launch.
    DsparkWriteContextAll, DsparkWriteContextAllArgs = "dspark_write_context_all" {
        kv0: read,
        kv1: read,
        kv2: read,
        kv_norm0: read,
        kv_norm1: read,
        kv_norm2: read,
        positions: read,
        freq: read,
        slots: read,
        plane: write,
        stage_stride: integer,
        eps: float,
    }
}

struct DsparkWriteContextAllKernel;

impl Kernel<DsparkWriteContextAll> for DsparkWriteContextAllKernel {
    fn launch(&self, a: DsparkWriteContextAllArgs<'_>) -> Result<()> {
        let tokens = a.kv0.len();
        if tokens == 0 {
            return Ok(());
        }
        let width = a.plane.width();
        let page = a.plane.shape()[1];
        let page_stride = page_stride(a.plane)?;
        let dim = a.kv0.width();
        let rope = 2 * a.freq.len();
        if is_sm100()?
            && dim == 512
            && rope == 64
            && a.kv0.dtype() == DType::Bf16
            && a.kv1.dtype() == DType::Bf16
            && a.kv2.dtype() == DType::Bf16
            && a.kv_norm0.dtype() == DType::Bf16
            && a.kv_norm1.dtype() == DType::Bf16
            && a.kv_norm2.dtype() == DType::Bf16
            && a.positions.dtype() == DType::I32
            && a.freq.dtype() == DType::F32
            && matches!(a.slots.dtype(), DType::I32 | DType::U32)
            && a.plane.dtype() == DType::Bf16
        {
            let slot_type = match a.slots.dtype() {
                DType::U32 => "*u32",
                _ => "*i32",
            };
            let module = compute::module(
                DSPARK_CUDA,
                &[
                    (
                        "KERNEL",
                        Value::Text("dsv41_dspark_write_context_all_sm100"),
                    ),
                    ("SLOT_TYPE", Value::Text(slot_type)),
                ],
            )?;
            let mut args = vec![
                Arg::Read(a.kv0),
                Arg::Read(a.kv1),
                Arg::Read(a.kv2),
                Arg::Read(a.kv_norm0),
                Arg::Read(a.kv_norm1),
                Arg::Read(a.kv_norm2),
                Arg::Read(a.positions),
                Arg::Read(a.freq),
                Arg::Read(a.slots),
                Arg::Write(a.plane),
                Arg::from(width),
                Arg::from(page),
                Arg::from(page_stride),
                Arg::from(a.stage_stride),
                Arg::from(a.eps),
            ];
            return compute::launch(
                &module,
                Grid {
                    blocks: [tokens, 3, 1],
                },
                &mut args,
            );
        }
        for (stage, (kv, kv_norm)) in [
            (a.kv0, a.kv_norm0),
            (a.kv1, a.kv_norm1),
            (a.kv2, a.kv_norm2),
        ]
        .into_iter()
        .enumerate()
        {
            call::<DsparkWriteContext>(DsparkWriteContextArgs {
                kv,
                kv_norm,
                positions: a.positions,
                freq: a.freq,
                slots: a.slots,
                plane: a.plane,
                stage_off: stage * a.stage_stride,
                eps: a.eps,
            })?;
        }
        Ok(())
    }
}

operator! {
    /// Prepares DSpark `next_ids`, `last_idx`, and resolved `draft_slots` (from `draft_tables`).
    DsparkPrepareEntries, DsparkPrepareEntriesArgs = "dspark_prepare_entries" {
        ids: read,
        positions: read,
        offsets: read,
        tables: read,
        chosen: read,
        commit: read,
        next_ids: write,
        last_idx: write,
        draft_slots: write,
        vocab_cap: integer,
        page_size: integer,
        is_verify: integer,
    }
}

struct DsparkPrepareEntriesKernel;

impl Kernel<DsparkPrepareEntries> for DsparkPrepareEntriesKernel {
    fn launch(&self, a: DsparkPrepareEntriesArgs<'_>) -> Result<()> {
        let rows = a.last_idx.len();
        let tokens = a.ids.len();
        if rows == 0 {
            return Ok(());
        }
        let max_pages = a.tables.width();
        if is_sm100()?
            && a.ids.dtype() == DType::U32
            && a.positions.dtype() == DType::I32
            && a.offsets.dtype() == DType::U32
            && a.tables.dtype() == DType::U32
            && a.chosen.dtype() == DType::U32
            && a.commit.dtype() == DType::U32
            && a.next_ids.dtype() == DType::U32
            && a.last_idx.dtype() == DType::U32
            && a.draft_slots.dtype() == DType::U32
        {
            let module = compute::module(
                DSPARK_CUDA,
                &[("KERNEL", Value::Text("dsv41_dspark_prepare_entries_sm100"))],
            )?;
            let mut args = vec![
                Arg::Read(a.ids),
                Arg::Read(a.positions),
                Arg::Read(a.offsets),
                Arg::Read(a.tables),
                Arg::Read(a.chosen),
                Arg::Read(a.commit),
                Arg::Write(a.next_ids),
                Arg::Write(a.last_idx),
                Arg::Write(a.draft_slots),
                Arg::from(rows),
                Arg::from(tokens),
                Arg::from(a.vocab_cap),
                Arg::from(max_pages),
                Arg::from(a.page_size),
                Arg::from(a.is_verify),
            ];
            return compute::launch(&module, Grid::linear(rows), &mut args);
        }
        let is_verify = a.is_verify != 0;
        let entry_block = if is_verify {
            (tokens / rows.max(1)).max(4).next_power_of_two().max(4)
        } else {
            128
        };
        let prep_constants: [Constant; 16] = [
            ("ids_ptr", U32_PTR),
            ("positions_ptr", I32_PTR),
            ("offsets_ptr", U32_PTR),
            ("tables_ptr", U32_PTR),
            ("chosen_ptr", U32_PTR),
            ("commit_ptr", U32_PTR),
            ("next_ids_ptr", U32_PTR),
            ("last_idx_ptr", U32_PTR),
            ("draft_slots_ptr", U32_PTR),
            ("rows", I64_ARG),
            ("tokens", I64_ARG),
            ("vocab_cap", I64_ARG),
            ("max_pages", I64_ARG),
            ("page_size", I64_ARG),
            ("IS_VERIFY", Value::Bool(is_verify)),
            ("BLOCK", Value::from(entry_block)),
        ];
        let prep_module = compute::module(PREPARE_ENTRIES_TRITON, &prep_constants)?;
        compute::launch(
            &prep_module,
            Grid::linear(rows),
            &mut [
                Arg::Read(a.ids),
                Arg::Read(a.positions),
                Arg::Read(a.offsets),
                Arg::Read(a.tables),
                Arg::Read(a.chosen),
                Arg::Read(a.commit),
                Arg::Write(a.next_ids),
                Arg::Write(a.last_idx),
                Arg::Write(a.draft_slots),
                Arg::from(rows),
                Arg::from(tokens),
                Arg::from(a.vocab_cap),
                Arg::from(max_pages),
                Arg::from(a.page_size),
            ],
        )
    }
}

operator! {
    /// Packs `[d0, d1, d2]` into `Proposal { tokens: [rows, 3] U32, parents: [rows, 3] I32 }` in
    /// one launch.
    DsparkPackProposal3, DsparkPackProposal3Args = "dspark_pack_proposal3" {
        d0: read,
        d1: read,
        d2: read,
        tokens_out: write,
        parents_out: write,
        vocab_cap: integer,
    }
}

struct DsparkPackProposal3Kernel;

impl Kernel<DsparkPackProposal3> for DsparkPackProposal3Kernel {
    fn launch(&self, a: DsparkPackProposal3Args<'_>) -> Result<()> {
        let rows = a.d0.len();
        if rows == 0 {
            return Ok(());
        }
        if is_sm100()?
            && a.d0.dtype() == DType::U32
            && a.d1.dtype() == DType::U32
            && a.d2.dtype() == DType::U32
            && a.tokens_out.dtype() == DType::U32
            && a.parents_out.dtype() == DType::I32
        {
            let module = compute::module(
                DSPARK_CUDA,
                &[("KERNEL", Value::Text("dsv41_dspark_pack_proposal3_sm100"))],
            )?;
            let mut args = vec![
                Arg::Read(a.d0),
                Arg::Read(a.d1),
                Arg::Read(a.d2),
                Arg::Write(a.tokens_out),
                Arg::Write(a.parents_out),
                Arg::from(rows),
                Arg::from(a.vocab_cap),
            ];
            return compute::launch(&module, Grid::linear(rows.div_ceil(32)), &mut args);
        }
        let pack_block = 64usize;
        let pack_constants: [Constant; 9] = [
            ("draft_ptr", U32_PTR),
            ("tokens_out_ptr", U32_PTR),
            ("parents_out_ptr", I32_PTR),
            ("rows", I64_ARG),
            ("step", I64_ARG),
            ("vocab_cap", I64_ARG),
            ("DRAFTS", Value::Integer(3)),
            ("BLOCK", Value::from(pack_block)),
            ("num_warps", Value::Integer(1)),
        ];
        let pack_module = compute::module(PACK_PROPOSAL_TRITON, &pack_constants)?;
        for (step, draft) in [a.d0, a.d1, a.d2].into_iter().enumerate() {
            compute::launch(
                &pack_module,
                Grid::linear(rows.div_ceil(pack_block).max(1)),
                &mut [
                    Arg::Read(draft),
                    Arg::Write(a.tokens_out),
                    Arg::Write(a.parents_out),
                    Arg::from(rows),
                    Arg::from(step),
                    Arg::from(a.vocab_cap),
                ],
            )?;
        }
        Ok(())
    }
}

operator! {
    /// Fused Markov embed lookup + BF16->FP32 shard GEMM/GEMV + `local_base` add + local top-1
    /// argmax (`[rows, 2]` I32), eliminating `IndexSelect`, cuBLASLt `Gemm`, and `[rows, shard]`
    /// FP32 HBM round-trips.
    DsparkMarkovLocalArgmax, DsparkMarkovLocalArgmaxArgs = "dspark_markov_local_argmax" {
        markov_embed: read,
        prev_ids: read,
        markov_weight: read,
        local_base: read,
        out_best: write,
        valid_cols: integer,
        rank_base: integer,
        step: integer,
        drafts: integer,
    }
}

struct DsparkMarkovLocalArgmaxKernel;

impl Kernel<DsparkMarkovLocalArgmax> for DsparkMarkovLocalArgmaxKernel {
    fn launch(&self, a: DsparkMarkovLocalArgmaxArgs<'_>) -> Result<()> {
        let rows = a.prev_ids.len();
        if rows == 0 {
            return Ok(());
        }
        let shard_stride = a.local_base.width();
        let k = a.markov_embed.width();
        let vocab = a.markov_embed.len();
        if is_sm100()?
            && rows <= 64
            && k == 256
            && a.markov_weight.width() == 256
            && a.valid_cols > 0
            && a.valid_cols <= shard_stride
            && a.valid_cols <= a.markov_weight.len()
            && vocab > 0
            && a.drafts > 0
            && a.step < a.drafts
            && a.markov_embed.dtype() == DType::Bf16
            && a.prev_ids.dtype() == DType::U32
            && a.markov_weight.dtype() == DType::Bf16
            && a.local_base.dtype() == DType::F32
            && a.out_best.dtype() == DType::I32
        {
            let sms = device_sms()?;
            let n_tiles = a.valid_cols.div_ceil(128);
            // Every BM in {8, 16, 32, 64} fits >= 2 CTAs/SM (`<= 100 KiB` incl. 1 KiB reserved
            // SMEM, `<= 64` TMEM cols in single-tile mode), so capping `parts` at `2 * sms` lets
            // TP4 (`n_tiles = 253 <= 296`) execute in one single-tile 5-warp wave (`1` tile/CTA).
            let parts = n_tiles.min(sms.saturating_mul(2)).clamp(1, 512);
            let mut partial = Tensor::temporary(&[rows, parts, 2], DType::I32);
            let module = compute::module(
                DSPARK_MARKOV_SM100,
                &[("kernel", Value::Text("dspark_markov_argmax_native"))],
            )?;
            let mut args = [
                Arg::Read(a.markov_embed),
                Arg::Read(a.prev_ids),
                Arg::Read(a.markov_weight),
                Arg::Read(a.local_base),
                Arg::Write(&mut partial),
                Arg::Write(a.out_best),
                Arg::from(rows),
                Arg::from(shard_stride),
                Arg::from(a.valid_cols),
                Arg::from(a.rank_base),
                Arg::from(a.step),
                Arg::from(a.drafts),
                Arg::from(vocab),
                Arg::from(parts),
            ];
            return compute::launch(&module, Grid::linear(1), &mut args);
        }

        let mut mk_emb = Tensor::temporary(&[rows, k], a.markov_embed.dtype());
        call::<IndexSelect>(IndexSelectArgs {
            x: a.markov_embed,
            indices: a.prev_ids,
            out: &mut mk_emb,
        })?;
        let mut local_mk = Tensor::temporary(&[rows, a.markov_weight.len()], DType::F32);
        call::<Gemm>(GemmArgs::nxk(&mk_emb, a.markov_weight, &mut local_mk))?;
        drop(mk_emb);
        call::<DsparkLocalArgmax>(DsparkLocalArgmaxArgs {
            local_base: a.local_base,
            local_mk: &local_mk,
            out_best: a.out_best,
            valid_cols: a.valid_cols,
            rank_base: a.rank_base,
            step: a.step,
            drafts: a.drafts,
        })
    }
}

pub(super) fn register() {
    register::kernel::<StreamMeanCat>("", StreamMeanCatKernel);
    register::kernel::<StreamMeanCatQuant>("", StreamMeanCatQuantKernel);
    register::kernel::<DsparkWriteContext>("", DsparkWriteContextKernel);
    register::kernel::<DsparkWriteContextAll>("", DsparkWriteContextAllKernel);
    register::kernel::<DsparkBuildBlock>("", DsparkBuildBlockKernel);
    register::kernel::<DsparkPrepareEntries>("", DsparkPrepareEntriesKernel);
    register::kernel::<DsparkPackProposal3>("", DsparkPackProposal3Kernel);
    register::kernel::<DsparkAttend>("", DsparkAttendKernel);
    register::kernel::<DsparkAttendInvQuant>("", DsparkAttendInvQuantKernel);
    register::kernel::<DsparkLocalArgmax>("", DsparkLocalArgmaxKernel);
    register::kernel::<DsparkMarkovLocalArgmax>("", DsparkMarkovLocalArgmaxKernel);
    register::kernel::<DsparkReduceArgmax>("", DsparkReduceArgmaxKernel);
    register::kernel::<DsparkPackDrafts>("", DsparkPackDraftsKernel);
    register::kernel::<DsparkPopDraft>("", DsparkPopDraftKernel);
    register::kernel::<LocalArgmax>("", LocalArgmaxKernel);
}

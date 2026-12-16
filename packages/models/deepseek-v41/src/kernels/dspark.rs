//! DSpark 3-layer speculative drafter and distributed local-top-1 argmax kernels; the drafter's
//! Markov chain is the shared `layers::nn::dspark::Markov`'s.

use hlse::compute::{self, Arg, Constant, File, Grid, Source, Started, Value};
use hlse::kernel::{Kernel, call};
use hlse::tensor::{DType, Tensor};
use hlse::{Error, Result, register};
use layers::ops::{Gemm, GemmArgs, TensorExt};

use super::kv::page_stride;
use super::{ATTEND_SM100, Param, capability_at_least, device_sms, launch, warps};

const DSPARK_PROPOSE_FILES: &[File] =
    &[hlse::kernel_file!("dspark_propose.py", "dspark_propose.py")];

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
const I64_PTR: Value = Value::Type {
    name: "*i64",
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
        hlse::kernel_file!("dspark_cuda.cu", "dspark_cuda.cu"),
        hlse::kernel_file!("dspark_cuda_build.py", "dspark_cuda_build.py"),
    ],
    module: "dspark_cuda_build",
};

/// Blackwell `sm_100a` `tcgen05` 2D-TMA multi-depth BF16-base DSpark Markov chain (`Source::Cuda`).
const DSPARK_MARKOV_BF16_SM100: Source = Source::Cuda {
    files: &[
        hlse::kernel_file!("dspark_markov_bf16_sm100.cu", "dspark_markov_bf16_sm100.cu"),
        hlse::kernel_file!("dspark_markov_bf16_build.py", "dspark_markov_bf16_build.py"),
    ],
    module: "dspark_markov_bf16_build",
};

/// Request-grouped Blackwell `sm_100a` `tcgen05` DSpark block attention (`8 heads x D drafts` per
/// CTA, sharing KV loads and MXFP8 dequant across all `D` draft tokens of a request).
const DSPARK_ATTEND_SM100: Source = Source::Cuda {
    files: &[
        hlse::kernel_file!("dspark_attend_sm100.cu", "dspark_attend_sm100.cu"),
        hlse::kernel_file!(
            "dspark_attend_sm100_build.py",
            "dspark_attend_sm100_build.py"
        ),
    ],
    module: "dspark_attend_sm100_build",
};

/// Physical split-N factor for local vocab argmax: fills idle SMs when `rows <= sms / 4` while
/// avoiding a second reduction launch once `rows` already saturates HBM bandwidth (`rows > sms / 4`).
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
        if capability_at_least(10, 0)?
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
        if capability_at_least(10, 0)?
            && dim == 512
            && rope == 64
            && a.kv.dtype() == DType::Bf16
            && a.kv_norm.dtype() == DType::Bf16
            && a.positions.dtype() == DType::I32
            && a.freq.dtype() == DType::F32
            && a.slots.dtype() == DType::I64
            && a.plane.dtype() == DType::Bf16
        {
            let module = compute::module(
                DSPARK_CUDA,
                &[("KERNEL", Value::Text("dsv41_dspark_write_context_sm100"))],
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
        if capability_at_least(10, 0)?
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
    DsparkAttentionQuant, DsparkAttentionQuantArgs = "dspark_attend_inv_quant" {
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

struct DsparkAttentionQuantKernel;

impl Kernel<DsparkAttentionQuant> for DsparkAttentionQuantKernel {
    fn launch(&self, a: DsparkAttentionQuantArgs<'_>) -> Result<()> {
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
        if heads == 64 && dim == 512 && (1..=5).contains(&a.drafts) && tokens == requests * a.drafts
        {
            let o_scale_mn_u32 = a.scales.dtype() == DType::U32;
            if o_scale_mn_u32 {
                let expected = [heads * dim / 128, tokens.next_multiple_of(128)];
                if a.scales.shape() != expected {
                    return Err(Error::new(format!(
                        "dspark_attend_h64_k64: MN-major U32 scales shape {:?}, expected {expected:?}",
                        a.scales.shape()
                    )));
                }
            }
            let mut fields = vec![
                ("kernel", Value::Text("dspark_attend_h64_k64_cuda")),
                ("WINDOW", Value::from(a.window)),
                ("PAGE", Value::from(page)),
            ];
            if o_scale_mn_u32 {
                fields.push(("O_SCALE_MN_U32", Value::Bool(true)));
            }
            let module = compute::module(ATTEND_SM100, &fields)?;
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
                Arg::from(tokens),
                Arg::from(width),
                Arg::from(pitch),
                Arg::from(page_stride),
                Arg::from(a.stage_off),
                Arg::from(a.drafts),
                Arg::from(a.scale),
            ];
            return compute::launch(
                &module,
                Grid {
                    blocks: [tokens, 1, 1],
                },
                &mut args,
            );
        }
        if (2..=5).contains(&a.drafts)
            && heads.is_multiple_of(8)
            && dim == 512
            && tokens == requests * a.drafts
        {
            let module =
                compute::module(DSPARK_ATTEND_SM100, &[("DRAFTS", Value::from(a.drafts))])?;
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
                Arg::from(a.scale),
            ];
            return compute::launch(
                &module,
                Grid {
                    blocks: [requests, heads / 8, 1],
                },
                &mut args,
            );
        }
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
        if capability_at_least(10, 0)?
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
        if capability_at_least(10, 0)?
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

/// One DSpark capture's part of `main_proj`'s MXFP8 input: the HC-4 stream mean of `h`
/// `[tokens, 4, dim]` BF16, quantized per 32 columns into columns `part * dim ..` of `codes`
/// `[tokens, parts * dim]` E4M3 and its scales: `[tokens, parts * dim / 32]` E8M0, or, 1-D, the
/// 128x4-swizzled layout of `[tokens.next_multiple_of(128), (parts * dim / 32).next_multiple_of(4)]`.
///
/// Each 32-column scale group lies inside one capture's slice, so the `parts` launches together
/// write the bytes one quantization of the concatenated means would. `codes` and `scales` are whole
/// `main_proj` input buffers (each part a handle of its own on the same elements); a part writes
/// only its slice.
pub struct StreamMeanQuantArgs<'a> {
    pub h: &'a Tensor,
    pub part: usize,
    pub parts: usize,
    pub codes: &'a mut Tensor,
    pub scales: &'a mut Tensor,
}

/// Whether [`start_stream_mean_quant`] / [`launch_stream_mean_quant`] serve the captures `h`
/// `[tokens, hc, dim]` on this device: `sm_100+`, BF16 HC-4 streams, `dim` a multiple of 1024.
pub fn stream_mean_quant_serves(h: &Tensor) -> Result<bool> {
    let shape = h.shape();
    Ok(capability_at_least(10, 0)?
        && shape.len() == 3
        && shape[1] == 4
        && shape[2].is_multiple_of(1024)
        && h.dtype() == DType::Bf16)
}

fn stream_mean_quant_launch<'a>(
    a: StreamMeanQuantArgs<'a>,
) -> Result<(compute::Module, Grid, Vec<Arg<'a>>)> {
    let shape = a.h.shape();
    let (tokens, dim) = (shape[0], shape[2]);
    if !stream_mean_quant_serves(a.h)?
        || a.parts == 0
        || a.part >= a.parts
        || a.codes.dtype() != DType::Fp8
    {
        return Err(Error::new(format!(
            "stream_mean_quant serves sm_100 BF16 HC-4 captures of a multiple of 1024 columns \
             into E4M3 codes, part < parts; got {shape:?} {:?} part {} of {}",
            a.h.dtype(),
            a.part,
            a.parts
        )));
    }
    let total_dim = a.parts * dim;
    // `codes` `[tokens, parts * dim]`; `scales` 2-D `[tokens, parts * dim / 32]` E8M0,
    // 1-D 128x4 swizzled E8M0, or DeepGEMM MN-major `[parts * dim / 128, align128(tokens)]` U32.
    let scale_layout = if a.scales.dtype() == DType::U32 {
        2usize
    } else if a.scales.shape().len() == 1 {
        1usize
    } else {
        0usize
    };
    let scale_shape = match scale_layout {
        2 => vec![total_dim / 128, tokens.next_multiple_of(128)],
        1 => vec![tokens.next_multiple_of(128) * (total_dim / 32).next_multiple_of(4)],
        _ => vec![tokens, total_dim / 32],
    };
    if a.scales.shape() != scale_shape || a.codes.shape() != [tokens, total_dim] {
        return Err(Error::new(format!(
            "stream_mean_quant: codes {:?} (expected {:?}), scales {:?} (expected {scale_shape:?})",
            a.codes.shape(),
            [tokens, total_dim],
            a.scales.shape()
        )));
    }
    let fields = if scale_layout == 2 {
        vec![
            ("KERNEL", Value::Text("dsv41_stream_mean_quant_sm100")),
            ("SCALE_LAYOUT", Value::from(2usize)),
        ]
    } else {
        vec![
            ("KERNEL", Value::Text("dsv41_stream_mean_quant_sm100")),
            ("SWIZZLE_SCALES", Value::Bool(scale_layout == 1)),
        ]
    };
    let module = compute::module(DSPARK_CUDA, &fields)?;
    let args = vec![
        Arg::Read(a.h),
        Arg::Write(a.codes),
        Arg::Write(a.scales),
        Arg::from(dim),
        Arg::from(a.part),
        Arg::from(a.parts),
    ];
    Ok((
        module,
        Grid {
            blocks: [tokens, dim / 1024, 1],
        },
        args,
    ))
}

/// Starts one capture's part ([`StreamMeanQuantArgs`]) beside the forward: it runs once the
/// capture exists while the forward goes on with the following layers, and is waited for before
/// `main_proj` reads the codes.
pub fn start_stream_mean_quant(a: StreamMeanQuantArgs<'_>) -> Result<Started<'_>> {
    let (module, grid, args) = stream_mean_quant_launch(a)?;
    compute::start(&module, grid, args)
}

/// Launches one capture's part ([`StreamMeanQuantArgs`]) in the forward's order.
pub fn launch_stream_mean_quant(a: StreamMeanQuantArgs<'_>) -> Result<()> {
    let (module, grid, mut args) = stream_mean_quant_launch(a)?;
    compute::launch(&module, grid, &mut args)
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
        if capability_at_least(10, 0)?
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
            && a.slots.dtype() == DType::I64
            && a.plane.dtype() == DType::Bf16
        {
            let module = compute::module(
                DSPARK_CUDA,
                &[(
                    "KERNEL",
                    Value::Text("dsv41_dspark_write_context_all_sm100"),
                )],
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
    /// Fused 3-stage `DsparkWriteContext` reading a single packed `[tokens, 3 * 512]` BF16
    /// projection produced by stacked `wkv_all`.
    DsparkWriteContextPacked, DsparkWriteContextPackedArgs = "dspark_write_context_packed" {
        kv_all: read,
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

struct DsparkWriteContextPackedKernel;

impl Kernel<DsparkWriteContextPacked> for DsparkWriteContextPackedKernel {
    fn launch(&self, a: DsparkWriteContextPackedArgs<'_>) -> Result<()> {
        let tokens = a.kv_all.len();
        if tokens == 0 {
            return Ok(());
        }
        let width = a.plane.width();
        let page = a.plane.shape()[1];
        let page_stride = page_stride(a.plane)?;
        let total_dim = a.kv_all.width();
        let rope = 2 * a.freq.len();
        if capability_at_least(10, 0)?
            && total_dim == 1536
            && rope == 64
            && a.kv_all.dtype() == DType::Bf16
            && a.kv_norm0.dtype() == DType::Bf16
            && a.kv_norm1.dtype() == DType::Bf16
            && a.kv_norm2.dtype() == DType::Bf16
            && a.positions.dtype() == DType::I32
            && a.freq.dtype() == DType::F32
            && a.slots.dtype() == DType::I64
            && a.plane.dtype() == DType::Bf16
        {
            let module = compute::module(
                DSPARK_CUDA,
                &[(
                    "KERNEL",
                    Value::Text("dsv41_dspark_write_context_packed_sm100"),
                )],
            )?;
            let mut args = vec![
                Arg::Read(a.kv_all),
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
        let stage_dim = total_dim / 3;
        for (stage, kv_norm) in [a.kv_norm0, a.kv_norm1, a.kv_norm2].into_iter().enumerate() {
            let kv = a
                .kv_all
                .narrow(1, stage * stage_dim, stage_dim)?
                .contiguous()?;
            call::<DsparkWriteContext>(DsparkWriteContextArgs {
                kv: &kv,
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
    /// Blackwell `sm_100a` multi-depth BF16-base greedy Markov chain writing `Proposal::{tokens,
    /// parents}` directly for single-shard (`tp = 1`) deployments with L2-hot `markov_weight`.
    DsparkMarkovChainBf16, DsparkMarkovChainBf16Args = "dspark_markov_chain_bf16" {
        embed: read,
        anchors: read,
        head: read,
        base: read,
        tokens_out: write,
        parents_out: write,
        columns: integer,
        first: integer,
        drafts: integer,
    }
}

struct DsparkMarkovChainBf16Kernel;

impl Kernel<DsparkMarkovChainBf16> for DsparkMarkovChainBf16Kernel {
    fn launch(&self, a: DsparkMarkovChainBf16Args<'_>) -> Result<()> {
        let rows = a.anchors.len();
        if rows == 0 || a.drafts == 0 {
            return Ok(());
        }
        let stride = a.base.width();
        let vocab = a.embed.len();
        let bias_stride = a.head.len();
        if a.columns == 0
            || a.columns > stride
            || a.columns > bias_stride
            || a.head.width() != 256
            || a.embed.width() != 256
            || a.base.dtype() != DType::Bf16
            || a.embed.dtype() != DType::Bf16
            || a.head.dtype() != DType::Bf16
            || a.anchors.dtype() != DType::U32
            || a.tokens_out.dtype() != DType::U32
            || a.parents_out.dtype() != DType::I32
        {
            return Err(Error::new(
                "dspark_markov_chain_bf16: incompatible operand shapes or dtypes",
            ));
        }

        // Size partial argmax slices to saturate device SMs (~5 CTAs/SM) while capping `parts` at
        // 128 so `dspark_markov_reduce_write_gather_kernel` always finishes in one 128-thread pass.
        let sms = device_sms()?.max(1);
        let max_parts = a.columns.div_ceil(1024).clamp(1, 128);
        let parts = sms.saturating_mul(5).div_ceil(rows).clamp(1, max_parts);

        let mut prev_embeds = Tensor::temporary(&[rows, 256], DType::Bf16);
        let mut bias = Tensor::temporary(&[rows, bias_stride], DType::Bf16);
        let mut partial = Tensor::temporary(&[rows, parts, 2], DType::I32);
        let module = compute::module(DSPARK_MARKOV_BF16_SM100, &[])?;

        // Phase 0: gather initial `[rows, 256]` BF16 anchor embeddings before depth 0.
        // Pass null (`0`) for tensors unused in phase 0 so the planner sees no read-before-write
        // edge on `bias` before `Gemm` populates it.
        compute::launch(
            &module,
            Grid::linear(1),
            &mut [
                Arg::Read(a.embed),
                Arg::Read(a.anchors),
                Arg::from(0usize),
                Arg::from(0usize),
                Arg::Write(&mut prev_embeds),
                Arg::from(0usize),
                Arg::from(0usize),
                Arg::from(0usize),
                Arg::from(rows),
                Arg::from(stride),
                Arg::from(bias_stride),
                Arg::from(a.columns),
                Arg::from(a.first),
                Arg::from(0usize),
                Arg::from(a.drafts),
                Arg::from(vocab),
                Arg::from(parts),
                Arg::from(0usize),
            ],
        )?;

        for step in 0..a.drafts {
            // Project `bias = prev_embeds @ head^T` via Blackwell 2SM cuBLASLt (`Gemm`).
            call::<Gemm>(GemmArgs::nxk(&prev_embeds, a.head, &mut bias))?;

            // Phase 1: coalesced streaming `base + bias` partial argmax, single-pass reduction
            // directly into `Proposal::{tokens, parents}`, and fused next-depth embedding gather.
            compute::launch(
                &module,
                Grid::linear(1),
                &mut [
                    Arg::Read(a.embed),
                    Arg::from(0usize),
                    Arg::Read(a.base),
                    Arg::Read(&bias),
                    Arg::Write(&mut prev_embeds),
                    Arg::Write(&mut partial),
                    Arg::Write(a.tokens_out),
                    Arg::Write(a.parents_out),
                    Arg::from(rows),
                    Arg::from(stride),
                    Arg::from(bias_stride),
                    Arg::from(a.columns),
                    Arg::from(a.first),
                    Arg::from(step),
                    Arg::from(a.drafts),
                    Arg::from(vocab),
                    Arg::from(parts),
                    Arg::from(1usize),
                ],
            )?;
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
        if capability_at_least(10, 0)?
            && a.ids.dtype() == DType::U32
            && a.positions.dtype() == DType::I32
            && a.offsets.dtype() == DType::U32
            && a.tables.dtype() == DType::U32
            && a.chosen.dtype() == DType::U32
            && a.commit.dtype() == DType::U32
            && a.next_ids.dtype() == DType::U32
            && a.last_idx.dtype() == DType::U32
            && a.draft_slots.dtype() == DType::I64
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
            ("draft_slots_ptr", I64_PTR),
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

/// Maximum draft-depth columns packed by one [`DsparkPackProposal`] CUDA launch.
pub(crate) const DSPARK_PACK_CHUNK: usize = 8;

operator! {
    /// Packs up to [`DSPARK_PACK_CHUNK`] contiguous draft-depth columns `[offset, offset + count)`
    /// of a `total_drafts`-wide linear chain into `Proposal { tokens_out [rows, total_drafts] U32,
    /// parents_out [rows, total_drafts] I32 }`.
    DsparkPackProposal, DsparkPackProposalArgs = "dspark_pack_proposal" {
        d0: read,
        d1: read,
        d2: read,
        d3: read,
        d4: read,
        d5: read,
        d6: read,
        d7: read,
        tokens_out: write,
        parents_out: write,
        offset: integer,
        count: integer,
        total_drafts: integer,
        vocab_cap: integer,
    }
}

/// Packs an arbitrary non-empty linear chain `drafts` (`[rows]` U32 per depth) into
/// `tokens_out` `[rows, drafts.len()]` U32 and `parents_out` `[rows, drafts.len()]` I32,
/// using one PDL CUDA launch for `drafts.len() <= 8` and 8-column slices beyond.
pub(crate) fn pack_dspark_proposal(
    drafts: &[Tensor],
    tokens_out: &mut Tensor,
    parents_out: &mut Tensor,
    vocab_cap: usize,
) -> Result<()> {
    let total_drafts = drafts.len();
    if total_drafts == 0 {
        return Err(Error::new("dspark_pack_proposal: empty draft chain"));
    }
    for (chunk_idx, chunk) in drafts.chunks(DSPARK_PACK_CHUNK).enumerate() {
        let offset = chunk_idx * DSPARK_PACK_CHUNK;
        let count = chunk.len();
        let pad = &chunk[0];
        let at = |i: usize| chunk.get(i).unwrap_or(pad);
        hlse::kernel::call::<DsparkPackProposal>(DsparkPackProposalArgs {
            d0: at(0),
            d1: at(1),
            d2: at(2),
            d3: at(3),
            d4: at(4),
            d5: at(5),
            d6: at(6),
            d7: at(7),
            tokens_out,
            parents_out,
            offset,
            count,
            total_drafts,
            vocab_cap,
        })?;
    }
    Ok(())
}

struct DsparkPackProposalKernel;

impl Kernel<DsparkPackProposal> for DsparkPackProposalKernel {
    fn launch(&self, a: DsparkPackProposalArgs<'_>) -> Result<()> {
        let rows = a.d0.len();
        if rows == 0 || a.count == 0 {
            return Ok(());
        }
        if a.count > DSPARK_PACK_CHUNK || a.offset + a.count > a.total_drafts {
            return Err(Error::new(format!(
                "dspark_pack_proposal: invalid slice offset={} count={} for total_drafts={}",
                a.offset, a.count, a.total_drafts
            )));
        }
        let inputs = [a.d0, a.d1, a.d2, a.d3, a.d4, a.d5, a.d6, a.d7];
        if capability_at_least(10, 0)?
            && inputs[..a.count].iter().all(|t| t.dtype() == DType::U32)
            && a.tokens_out.dtype() == DType::U32
            && a.parents_out.dtype() == DType::I32
        {
            let module = compute::module(
                DSPARK_CUDA,
                &[("KERNEL", Value::Text("dsv41_dspark_pack_proposal_sm100"))],
            )?;
            let mut args = vec![
                Arg::Read(a.d0),
                Arg::Read(a.d1),
                Arg::Read(a.d2),
                Arg::Read(a.d3),
                Arg::Read(a.d4),
                Arg::Read(a.d5),
                Arg::Read(a.d6),
                Arg::Read(a.d7),
                Arg::Write(a.tokens_out),
                Arg::Write(a.parents_out),
                Arg::from(rows),
                Arg::from(a.offset),
                Arg::from(a.count),
                Arg::from(a.total_drafts),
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
            ("DRAFTS", Value::from(a.total_drafts)),
            ("BLOCK", Value::from(pack_block)),
            ("num_warps", Value::Integer(1)),
        ];
        let pack_module = compute::module(PACK_PROPOSAL_TRITON, &pack_constants)?;
        for (j, draft) in inputs[..a.count].iter().enumerate() {
            compute::launch(
                &pack_module,
                Grid::linear(rows.div_ceil(pack_block).max(1)),
                &mut [
                    Arg::Read(draft),
                    Arg::Write(a.tokens_out),
                    Arg::Write(a.parents_out),
                    Arg::from(rows),
                    Arg::from(a.offset + j),
                    Arg::from(a.vocab_cap),
                ],
            )?;
        }
        Ok(())
    }
}

pub(super) fn register() {
    register::kernel::<StreamMeanCat>("", StreamMeanCatKernel);
    register::kernel::<DsparkWriteContext>("", DsparkWriteContextKernel);
    register::kernel::<DsparkWriteContextAll>("", DsparkWriteContextAllKernel);
    register::kernel::<DsparkWriteContextPacked>("", DsparkWriteContextPackedKernel);
    register::kernel::<DsparkMarkovChainBf16>("", DsparkMarkovChainBf16Kernel);
    register::kernel::<DsparkBuildBlock>("", DsparkBuildBlockKernel);
    register::kernel::<DsparkPrepareEntries>("", DsparkPrepareEntriesKernel);
    register::kernel::<DsparkPackProposal>("", DsparkPackProposalKernel);
    register::kernel::<DsparkAttend>("", DsparkAttendKernel);
    register::kernel::<DsparkAttentionQuant>("", DsparkAttentionQuantKernel);
    register::kernel::<DsparkReduceArgmax>("", DsparkReduceArgmaxKernel);
    register::kernel::<DsparkPackDrafts>("", DsparkPackDraftsKernel);
    register::kernel::<DsparkPopDraft>("", DsparkPopDraftKernel);
    register::kernel::<LocalArgmax>("", LocalArgmaxKernel);
}

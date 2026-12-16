//! DSpark 3-layer speculative drafter (`mtp.{0,1,2}`) for DeepSeek-V4.1.
//!
//! Architecture (matching the checkpoint's `inference/model.py` `DSparkBlock`):
//! - Target backbone captures `h` entering `dspark_target_layer_ids = [37, 38, 39]`, averages
//!   across `hc_mult = 4` streams, concatenates (`[tokens, 3 * 5120]`), and projects via
//!   `main_norm(main_proj(...)) -> main_x [tokens, 5120]` BF16, a temporary of the same forward.
//! - Inside the target's own forward of a prompt chunk or a verification (`DeepseekV41::forward`,
//!   once the target chose its tokens and, in a verification, `Accept` judged which drafts stand),
//!   `Dspark::propose` runs once per step over the step's `tokens` and `rows`:
//!     1. Projects `main_x` through each stage's `wkv`, writes MXFP8 context keys into the
//!        single-plane draft cache (`drafter`, 3 stages × 272 BF16 = 816 <= 1216 BF16).
//!     2. Builds the `D` (`1..=config.dspark.dspark_block_size`) draft block `[anchor, noise, ...]`
//!        per request and runs all 3 `DraftBlock`s ONCE with non-causal block attention over
//!        `[last 128 context, D block]`.
//!     3. Projects `target_head(norm(hc_pre(h)))` (`[rows * D, vocab]` FP32) and runs the `D`-step
//!        Markov chain (`layers::nn::dspark::Markov` over `mtp.2.markov_head.{embed, head}`, an
//!        FP32 chain) to produce `(d0, ..., d_{D-1})`.
//!     4. Packs `(d0, ..., d_{D-1})` into the step's `[rows, D]` `Proposal`, which the forward
//!        returns with the target's tokens (`Outputs::propose`).

use std::cell::OnceCell;

use hlse::checkpoint::AxisRuns;
use hlse::compute::Started;
use hlse::model::Proposal;
use hlse::progress::{Acceptance, Drafting, Rule};
use layers::nn::dspark::Markov;
use layers::nn::{Embedding, RmsNorm};
use layers::ops::{
    DraftBlock as DraftBlockOp, DraftBlockArgs, KvWrite, KvWriteArgs, Mxfp8Gemm, Mxfp8GemmArgs,
};
use layers::prelude::*;
use layers::step::greedy;

use crate::attention::{MARK, PLANE_FIELDS, Rope, win_stride_bf16};
use crate::config::{AttentionConfig, Config, MAX_DSPARK_BLOCK_SIZE};
use crate::hyper::{Connection, HcMixes, NormQuant, Partial, Streams, lamport_reduce_argmax};
use crate::kernels::{
    DsparkAttend, DsparkAttendArgs, DsparkAttentionQuant, DsparkAttentionQuantArgs,
    DsparkBuildBlock, DsparkBuildBlockArgs, DsparkMarkovChainBf16, DsparkMarkovChainBf16Args,
    DsparkPrepareEntries, DsparkPrepareEntriesArgs, DsparkWriteContext, DsparkWriteContextAll,
    DsparkWriteContextAllArgs, DsparkWriteContextArgs, DsparkWriteContextPacked,
    DsparkWriteContextPackedArgs, MEGA_MOE_MAX_TOKENS, MEGA_MOE_STAGED_ACTS, MEGA_MOE_STAGED_TOPK,
    Quantize, QuantizeArgs, RopeHeads, RopeHeadsArgs, RopeHeadsInvQuant, RopeHeadsInvQuantArgs,
    SplitQKvNorm, SplitQKvNormArgs, StreamMeanCat, StreamMeanCatArgs, StreamMeanQuantArgs,
    capability_at_least, launch_stream_mean_quant, mega_moe_step_max_tokens, pack_dspark_proposal,
    start_stream_mean_quant, supports_tcgen05_sm10x,
};
use crate::linear::{BlockScaled, Head, quantize_swizzled};
use crate::moe::Experts;

/// One DSpark stage's attention (`mtp.{0,1,2}.attn`).
struct DraftAttention {
    /// `[q_lora_rank + head_dim, hidden]` E4M3: `wq_a` stacked with `wkv`.
    wq_kv: BlockScaled,
    /// `[head_dim, hidden]` E4M3: standalone `wkv` for fast context KV projection of `main_x`.
    wkv: BlockScaled,
    q_norm: Tensor,
    wq_b: BlockScaled,
    kv_norm: Tensor,
    wo_a: BlockScaled,
    wo_b: BlockScaled,
    sink: Tensor,
    stage_off: usize,
    window: usize,
    heads: usize,
    groups: usize,
    head_dim: usize,
    q_lora_rank: usize,
    eps: f32,
}

/// Per-step borrowed draft-cache geometry shared across the 3 DSpark layers.
struct DraftStep<'a> {
    block_pos: &'a Tensor,
    anchor_pos: &'a Tensor,
    tables: &'a Tensor,
    plane: &'a Tensor,
    rope: &'a Rope,
    drafts: usize,
    mega_max_tokens: usize,
}

impl DraftAttention {
    fn new(
        hidden: usize,
        eps: f32,
        attn: &AttentionConfig,
        weights: Weights<'_>,
        mesh: &DeviceMesh,
        stage: usize,
    ) -> Result<Self> {
        let split = mesh.tensor;
        let parts = split.parts as usize;
        let (column, row) = match parts {
            1 => (Parallel::None, Parallel::None),
            _ => (Parallel::Column(split), Parallel::Row(split)),
        };

        let dim = attn.head_dim;
        let q_lora_rank = attn.q_lora_rank;
        let total_heads = attn.num_attention_heads;
        let total_groups = attn.o_groups;
        let o_lora_rank = attn.o_lora_rank;
        let fp8 = weights.with_dtype(DType::Fp8);
        let scales = weights.with_dtype(DType::E8m0);

        let whole: AxisRuns<'_> = &[];
        let wq_kv_weight = Weights::concat(
            &[q_lora_rank + dim, hidden],
            &[
                (fp8.at("wq_a").at("weight"), whole),
                (fp8.at("wkv").at("weight"), whole),
            ],
        )?;
        let wq_kv_scale = Weights::concat(
            &[(q_lora_rank + dim) / 32, hidden / 32],
            &[
                (scales.at("wq_a").at("scale"), whole),
                (scales.at("wkv").at("scale"), whole),
            ],
        )?;
        let wq_kv_arranged = Weights::concat(
            &[(q_lora_rank + dim) / 32, hidden / 32],
            &[
                (
                    scales
                        .at("wq_a")
                        .at("scale")
                        .layout(Mxfp8Gemm::WEIGHT_SCALES),
                    whole,
                ),
                (
                    scales
                        .at("wkv")
                        .at("scale")
                        .layout(Mxfp8Gemm::WEIGHT_SCALES),
                    whole,
                ),
            ],
        )?;
        let wq_kv_product_scale =
            wq_kv_arranged.reshape(&[wq_kv_arranged.shape().iter().product()])?;
        // Slice `wkv` zero-copy from the tail of `wq_kv` instead of loading `wkv.{weight,scale}`
        // a second time: dim 0 is contiguous and 1024B/256B aligned (`q_lora_rank = 1280`).
        let wkv_weight = wq_kv_weight.narrow(0, q_lora_rank, dim)?;
        let wkv_scale = wq_kv_scale.narrow(0, q_lora_rank / 32, dim / 32)?;

        Ok(Self {
            wq_kv: BlockScaled::from_parts_arranged(
                wq_kv_weight,
                Some(wq_kv_scale),
                Some(wq_kv_product_scale),
            )?,
            wkv: BlockScaled::from_parts(wkv_weight, Some(wkv_scale))?,
            q_norm: weights
                .at("q_norm")
                .at("weight")
                .tensor(&[q_lora_rank], Parallel::None)?,
            wq_b: BlockScaled::new(fp8.at("wq_b"), q_lora_rank, total_heads * dim, column)?,
            kv_norm: weights
                .at("kv_norm")
                .at("weight")
                .tensor(&[dim], Parallel::None)?,
            wo_a: BlockScaled::new_grouped(
                fp8.at("wo_a"),
                total_heads * dim / total_groups,
                total_groups * o_lora_rank,
                total_groups / parts,
                column,
            )?,
            wo_b: BlockScaled::new(fp8.at("wo_b"), total_groups * o_lora_rank, hidden, row)?,
            sink: weights
                .with_dtype(DType::F32)
                .at("attn_sink")
                .tensor(&[total_heads], column)?,
            stage_off: stage * win_stride_bf16(dim),
            window: attn.sliding_window,
            heads: total_heads / parts,
            groups: total_groups / parts,
            head_dim: dim,
            q_lora_rank,
            eps,
        })
    }

    fn reduces(&self) -> bool {
        self.wo_b.reduces()
    }

    /// Non-causal block attention over pre-quantized `(x_codes, x_scales)` for the
    /// `rows * step.drafts` draft tokens over the sliding window plus the block's own keys,
    /// returning this TP rank's pre-allreduce output as [`Partial`]. Invokes `before_out` right
    /// before `wo_b` (after `wo_a`) to preserve the `wo_b` -> Lamport PDL dependency edge.
    fn forward_quantized_local<F>(
        &self,
        x: (&Tensor, &Tensor),
        step: &DraftStep<'_>,
        before_out: F,
    ) -> Result<Partial>
    where
        F: FnOnce() -> Result<()>,
    {
        let (x_codes, x_scales) = x;
        let (block_pos, anchor_pos, draft_tables, draft_plane, rope) = (
            step.block_pos,
            step.anchor_pos,
            step.tables,
            step.plane,
            step.rope,
        );
        let tokens = x_codes.len();
        let (heads, dim) = (self.heads, self.head_dim);
        let rotation = rope.of(false);

        let q_kv = self
            .wq_kv
            .forward_quantized(x_codes, x_scales, 1, DType::Bf16)?;
        let mut qr_codes = Tensor::temporary(&[tokens, self.q_lora_rank], DType::Fp8);
        let mn_major_qr_scales = capability_at_least(10, 0)?
            && self.q_lora_rank == 1280
            && dim == 512
            && rotation.freq.len() == 32
            && self.wq_b.uses_deepgemm(tokens)?;
        let swizzle_qr_scales = !mn_major_qr_scales
            && tokens > 16
            && capability_at_least(10, 0)?
            && self.q_lora_rank == 1280
            && dim == 512
            && rotation.freq.len() == 32
            && self.wq_b.is_fp8();
        let mut qr_scales = if mn_major_qr_scales {
            Tensor::temporary(
                &[self.q_lora_rank / 128, tokens.next_multiple_of(128)],
                DType::U32,
            )
        } else if swizzle_qr_scales {
            Tensor::temporary(
                &[tokens.next_multiple_of(128) * (self.q_lora_rank / 32).next_multiple_of(4)],
                DType::E8m0,
            )
        } else {
            Tensor::temporary(&[tokens, self.q_lora_rank / 32], DType::E8m0)
        };
        let mut block_k_codes = Tensor::temporary(&[tokens, dim], DType::Fp8);
        let mut block_k_scales = Tensor::temporary(&[tokens, dim / 32], DType::E8m0);
        call::<SplitQKvNorm>(SplitQKvNormArgs {
            q_kv: &q_kv,
            q_norm: &self.q_norm,
            kv_norm: &self.kv_norm,
            positions: block_pos,
            rotation,
            eps: self.eps,
            qr_codes: &mut qr_codes,
            qr_scales: &mut qr_scales,
            key_codes: &mut block_k_codes,
            key_scales: &mut block_k_scales,
        })?;
        drop(q_kv);

        let mut query = self
            .wq_b
            .forward_quantized(&qr_codes, &qr_scales, 1, DType::Bf16)?
            .reshape(&[tokens, heads, dim])?;
        drop((qr_codes, qr_scales));

        let mut att_codes = Tensor::temporary(&[tokens, heads * dim], DType::Fp8);
        let mn_major_wo = if self.wo_b.is_fp8() && !self.wo_a.reduces() {
            self.wo_b.uses_deepgemm_publish(Axis::Tensor, tokens)?
        } else {
            false
        };
        let use_h64_dspark = supports_tcgen05_sm10x()?
            && heads == 64
            && dim == 512
            && (1..=5).contains(&step.drafts)
            && tokens == anchor_pos.len() * step.drafts;
        let mn_major_att_scales = use_h64_dspark
            && self.wo_b.is_fp8()
            && !self.wo_a.reduces()
            && self
                .wo_a
                .uses_deepgemm_batched_quant(tokens, self.groups, mn_major_wo)?;
        let mut att_scales = if mn_major_att_scales {
            Tensor::temporary(
                &[heads * dim / 128, tokens.next_multiple_of(128)],
                DType::U32,
            )
        } else {
            Tensor::temporary(&[tokens, heads * dim / 32], DType::E8m0)
        };
        if supports_tcgen05_sm10x()?
            && heads.is_multiple_of(16)
            && dim == 512
            && step.drafts <= MAX_DSPARK_BLOCK_SIZE
        {
            // `dspark_attend_inv_quant_sm100` fuses forward partial Q-RoPE into its Q load,
            // eliminating standalone `RopeHeads` launches across all 3 DSpark stages.
            call::<DsparkAttentionQuant>(DsparkAttentionQuantArgs {
                query: &query,
                block_k_codes: &block_k_codes,
                block_k_scales: &block_k_scales,
                draft_plane,
                tables: draft_tables,
                anchor_pos,
                block_pos,
                sink: &self.sink,
                freq: rope.plain_freq(),
                codes: &mut att_codes,
                scales: &mut att_scales,
                stage_off: self.stage_off,
                window: self.window,
                drafts: step.drafts,
                scale: 1.0 / (dim as f32).sqrt(),
            })?;
            drop((query, block_k_codes, block_k_scales));
        } else {
            call::<RopeHeads>(RopeHeadsArgs {
                x: &mut query,
                positions: block_pos,
                rotation,
                quantize: false,
                inverse: false,
            })?;
            let mut attended = query.like();
            call::<DsparkAttend>(DsparkAttendArgs {
                query: &query,
                block_k_codes: &block_k_codes,
                block_k_scales: &block_k_scales,
                draft_plane,
                tables: draft_tables,
                anchor_pos,
                sink: &self.sink,
                out: &mut attended,
                stage_off: self.stage_off,
                window: self.window,
                drafts: step.drafts,
                scale: 1.0 / (dim as f32).sqrt(),
            })?;
            drop((query, block_k_codes, block_k_scales));

            call::<RopeHeadsInvQuant>(RopeHeadsInvQuantArgs {
                x: &attended,
                positions: block_pos,
                rotation,
                codes: &mut att_codes,
                scales: &mut att_scales,
            })?;
            drop(attended);
        }
        if self.wo_b.is_fp8() && !self.wo_a.reduces() {
            let (grp_codes, grp_scales) = self.wo_a.forward_quantized_to_mxfp8(
                &att_codes,
                &att_scales,
                self.groups,
                mn_major_wo,
            )?;
            drop((att_codes, att_scales));
            before_out()?;
            let (out, published) =
                self.wo_b
                    .local_quantized_publish(Axis::Tensor, &grp_codes, &grp_scales)?;
            return Ok(if published {
                Partial::Published(out)
            } else {
                Partial::Rows(out)
            });
        }
        let grouped =
            self.wo_a
                .forward_quantized(&att_codes, &att_scales, self.groups, DType::Bf16)?;
        drop((att_codes, att_scales));
        before_out()?;
        Ok(Partial::Rows(self.wo_b.local(&grouped, 1, DType::Bf16)?))
    }
}

/// One DSpark transformer block (`mtp.{0,1,2}`): hyper-connected `DraftAttention` + 128/3 MoE.
struct DraftBlock {
    attn_connection: Connection,
    attn_norm: RmsNorm,
    attn: DraftAttention,
    ffn_connection: Connection,
    ffn_norm: RmsNorm,
    ffn: Experts,
}

enum DraftTail<'a> {
    NextNormQuant {
        connection: &'a Connection,
        norm: &'a RmsNorm,
        wq_kv_uses_deepgemm: bool,
    },
    FinalNorm(&'a RmsNorm),
    FinalNormQuant(&'a RmsNorm),
}

/// What a draft block hands the next: the streams, their spread and the next block's normalized
/// input (boxed, as `BlockOut`), the final normalized BF16 rows, or the final fused MXFP8
/// normalized codes and scales directly for the MXFP8 draft `lm_head`.
enum DraftOut {
    Streams(Box<(Tensor, HcMixes, NormQuant, Option<HcMixes>)>),
    Normalized(Tensor),
    NormalizedQuant(Tensor, Tensor),
}

impl DraftBlock {
    fn new(config: &Config, weights: Weights<'_>, mesh: &DeviceMesh, stage: usize) -> Result<Self> {
        let eps = config.rms_norm_eps;
        let hidden = config.hidden_size;
        let (experts, top) = (
            config.dspark.dspark_n_routed_experts,
            config.dspark.dspark_num_experts_per_tok,
        );
        Ok(Self {
            attn_connection: Connection::new(&weights, "hc_attn", config.hyper.hc_mult, hidden)?,
            attn_norm: RmsNorm::new(weights.at("attn_norm"), hidden, eps)?,
            attn: DraftAttention::new(
                hidden,
                eps,
                &config.attention,
                weights.at("attn"),
                mesh,
                stage,
            )?,
            ffn_connection: Connection::new(&weights, "hc_ffn", config.hyper.hc_mult, hidden)?,
            ffn_norm: RmsNorm::new(weights.at("ffn_norm"), hidden, eps)?,
            ffn: Experts::new_with(
                hidden,
                &config.moe,
                weights.at("ffn"),
                mesh,
                experts,
                top,
                "",
                true,
            )?,
        })
    }

    fn forward(
        &self,
        h: Tensor,
        pre: (Option<HcMixes>, Option<NormQuant>, Option<HcMixes>),
        tail: DraftTail<'_>,
        streams: &Streams,
        step: &DraftStep<'_>,
    ) -> Result<DraftOut> {
        let (pre_spread, pre_input, pre_attn_spread) = pre;
        let sm100 = capability_at_least(10, 0)?;
        let (mut attn_spread, precomputed_attn_spread) = match pre_attn_spread {
            Some(spread) => (spread, true),
            None => (streams.spread(&self.attn_connection, &h)?, false),
        };
        let attn_started = if precomputed_attn_spread {
            None
        } else {
            streams.start_spread(&self.attn_connection, &h, &mut attn_spread)?
        };
        let (x, x_codes, x_scales) = match pre_input {
            Some(inp) => inp,
            None => {
                let mn_major_wq_kv = sm100 && self.attn.wq_kv.uses_deepgemm(h.len())?;
                let swizzle_wq_kv = !mn_major_wq_kv
                    && sm100
                    && h.len() > 16
                    && h.width().is_multiple_of(32)
                    && self.attn.wq_kv.is_fp8();
                streams.read_norm_quant_with_layout(
                    &h,
                    pre_spread.as_ref(),
                    &self.attn_norm,
                    sm100,
                    swizzle_wq_kv,
                    mn_major_wq_kv,
                )?
            }
        };
        drop((pre_spread, x));
        let f = self
            .attn
            .forward_quantized_local((&x_codes, &x_scales), step, move || {
                attn_started.map_or(Ok(()), Started::wait)
            })?;
        drop((x_codes, x_scales));
        let (h, x, x_codes, x_scales, mega_staged, precomputed_ffn_spread) = if self.attn.reduces()
        {
            let (h, x, x_codes, x_scales) = streams.all_reduce_write_and_read_norm_quant(
                f,
                &h,
                &attn_spread,
                &self.ffn_norm,
                false,
                false,
            )?;
            (h, x, x_codes, x_scales, None, None)
        } else {
            let rows = f.into_rows()?;
            let staged = if self.ffn.is_mega_moe() {
                if let Some((mut sym, offsets)) =
                    self.ffn
                        .mega_moe_staging(h.len(), h.width(), step.mega_max_tokens)?
                {
                    if let Some((h_mid, x, next_spread)) = streams
                        .write_and_read_norm_mega_mhc_stage_mega(
                            &rows,
                            &h,
                            &attn_spread,
                            (&self.ffn_connection, &self.ffn_norm),
                            &mut sym,
                            offsets,
                        )?
                    {
                        Some((h_mid, x, sym, offsets, Some(next_spread)))
                    } else {
                        streams
                            .write_and_read_norm_stage_mega(
                                &rows,
                                &h,
                                &attn_spread,
                                &self.ffn_norm,
                                &mut sym,
                                None,
                                offsets,
                            )?
                            .map(|(h_mid, x)| (h_mid, x, sym, offsets, None))
                    }
                } else {
                    None
                }
            } else {
                None
            };
            if let Some((h, x, sym, offsets, next_spread)) = staged {
                (
                    h,
                    x,
                    Tensor::unbound(),
                    Tensor::unbound(),
                    Some((sym, offsets)),
                    next_spread,
                )
            } else if let Some((h, (x, x_codes, x_scales), next_spread)) = streams
                .write_and_read_norm_mega_mhc_quant(
                    &rows,
                    &h,
                    &attn_spread,
                    (&self.ffn_connection, &self.ffn_norm),
                    false,
                    false,
                )?
            {
                (h, x, x_codes, x_scales, None, Some(next_spread))
            } else {
                let (h, x, x_codes, x_scales) = streams.write_and_read_norm_quant_opts(
                    &rows,
                    &h,
                    &attn_spread,
                    &self.ffn_norm,
                    false,
                    false,
                )?;
                (h, x, x_codes, x_scales, None, None)
            }
        };
        drop(attn_spread);

        let (mut ffn_spread, precomputed_spread) = match precomputed_ffn_spread {
            Some(spread) => (spread, true),
            None => (streams.spread(&self.ffn_connection, &h)?, false),
        };
        let ffn_started = if precomputed_spread {
            None
        } else {
            streams.start_spread(&self.ffn_connection, &h, &mut ffn_spread)?
        };
        let f = if let Some((mut sym, offsets)) = mega_staged {
            let topk_staged = self
                .ffn
                .try_stage_mega_routes(&x, &mut sym, offsets, None)?;
            let staged_flags =
                MEGA_MOE_STAGED_ACTS | if topk_staged { MEGA_MOE_STAGED_TOPK } else { 0 };
            self.ffn.forward_mega_staged(
                &x,
                None,
                None,
                sym,
                staged_flags,
                step.mega_max_tokens,
                move || ffn_started.map_or(Ok(()), Started::wait),
            )?
        } else {
            self.ffn.forward_quantized_local_with_max_tokens(
                &x,
                &x_codes,
                &x_scales,
                step.mega_max_tokens,
                move || ffn_started.map_or(Ok(()), Started::wait),
            )?
        };
        drop((x, x_codes, x_scales));
        match tail {
            DraftTail::NextNormQuant {
                connection: next_connection,
                norm: next_norm,
                wq_kv_uses_deepgemm,
            } => {
                let swizzle_wq_kv = sm100
                    && h.len() > 16
                    && h.width().is_multiple_of(32)
                    && self.attn.wq_kv.is_fp8();
                let (h_next, nx, nc, ns, next_attn_spread) = if self.ffn.reduces() {
                    let (h_next, nx, nc, ns) = streams.all_reduce_write_and_read_norm_quant(
                        f,
                        &h,
                        &ffn_spread,
                        next_norm,
                        sm100,
                        swizzle_wq_kv,
                    )?;
                    (h_next, nx, nc, ns, None)
                } else {
                    let can_mega_mhc =
                        wq_kv_uses_deepgemm || h.len() <= crate::kernels::BLOCK_LINEAR_MAX_ROWS;
                    let mega_res = if can_mega_mhc && let crate::hyper::Partial::Rows(ref rows) = f
                    {
                        streams
                            .write_and_read_norm_mega_mhc_quant(
                                rows,
                                &h,
                                &ffn_spread,
                                (next_connection, next_norm),
                                sm100,
                                wq_kv_uses_deepgemm,
                            )?
                            .map(|(h_next, (nx, nc, ns), next_spread)| {
                                (h_next, nx, nc, ns, Some(next_spread))
                            })
                    } else {
                        None
                    };
                    if let Some(done) = mega_res {
                        done
                    } else {
                        let (h_next, nx, nc, ns) = streams.write_and_read_norm_quant_opts(
                            &f.into_rows()?,
                            &h,
                            &ffn_spread,
                            next_norm,
                            sm100,
                            swizzle_wq_kv,
                        )?;
                        (h_next, nx, nc, ns, None)
                    }
                };
                Ok(DraftOut::Streams(Box::new((
                    h_next,
                    ffn_spread,
                    (nx, nc, ns),
                    next_attn_spread,
                ))))
            }
            DraftTail::FinalNorm(final_norm) => {
                let normalized = streams.all_reduce_write_and_read_norm(
                    f,
                    &h,
                    &ffn_spread,
                    final_norm,
                    self.ffn.reduces(),
                )?;
                Ok(DraftOut::Normalized(normalized))
            }
            DraftTail::FinalNormQuant(final_norm) => {
                let swizzle_out = sm100 && h.len() > 16 && h.width().is_multiple_of(32);
                let (nc, ns) = if self.ffn.reduces() {
                    let (_h_next, _x, nc, ns) = streams.all_reduce_write_and_read_norm_quant(
                        f,
                        &h,
                        &ffn_spread,
                        final_norm,
                        sm100,
                        swizzle_out,
                    )?;
                    (nc, ns)
                } else {
                    streams.write_and_read_norm_final_quant(
                        &f.into_rows()?,
                        &h,
                        &ffn_spread,
                        final_norm,
                        swizzle_out,
                    )?
                };
                Ok(DraftOut::NormalizedQuant(nc, ns))
            }
        }
    }
}

/// The checkpoint's `dspark_target_layer_ids`, validated against the target and bound to the
/// drafter's capture slots.
///
/// `main_proj` reads the captures concatenated in the order the target's forward reaches their
/// layers: the reference `Transformer.forward` appends a layer's stream mean as it passes the
/// layer. Slot `k` therefore holds the `k`-th lowest target layer, whatever order the checkpoint
/// lists the layers in. Each layer is captured once, so the layers are distinct, and each is a
/// layer of the target.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TargetLayers(Vec<usize>);

impl TargetLayers {
    /// Binds `ids` (`dspark_target_layer_ids`) to capture slots for a target of `layers` layers.
    ///
    /// Errors when `ids` is empty, names a layer twice, or names a layer at or past `layers`.
    pub fn new(ids: &[usize], layers: usize) -> Result<Self> {
        if ids.is_empty() {
            return Err(Error::new(
                "DSpark requires at least one target layer in dspark_target_layer_ids",
            ));
        }
        let mut slots = ids.to_vec();

        // Ascending: the order the target's forward captures them in.
        slots.sort_unstable();
        if slots.windows(2).any(|pair| pair[0] == pair[1]) {
            return Err(Error::new(format!(
                "DSpark target layers {ids:?} name a layer twice"
            )));
        }
        if slots.last().is_some_and(|&last| last >= layers) {
            return Err(Error::new(format!(
                "DSpark target layers {ids:?} name a layer past the target's {layers}"
            )));
        }
        Ok(Self(slots))
    }

    /// Number of captured target layers.
    pub fn len(&self) -> usize {
        self.0.len()
    }

    /// Whether no target layers are configured.
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// The capture slot of target layer `layer`, `None` for a layer the drafter does not read.
    pub fn slot(&self, layer: usize) -> Option<usize> {
        self.0.iter().position(|target| *target == layer)
    }
}

/// `main_proj`'s MXFP8 input `[tokens, n_targets * hidden]` and its scales ([`Dspark::main_input`]),
/// with one handle on each per capture slot for the slice that slot writes.
pub struct MainInput {
    codes: Tensor,
    scales: Tensor,
    code_parts: Vec<Tensor>,
    scale_parts: Vec<Tensor>,
}

impl MainInput {
    /// Each capture slot's `(codes, scales)` handles.
    fn parts(&mut self) -> Vec<(&mut Tensor, &mut Tensor)> {
        self.code_parts
            .iter_mut()
            .zip(self.scale_parts.iter_mut())
            .collect()
    }
}

/// The target layers' captured inputs, and with a [`MainInput`] the stream mean + MXFP8 quant of
/// each into its slice of `main_proj`'s input as soon as the capture is made: the earlier
/// captures' parts are started beside the forward (they run beside the following layers), and
/// only the last capture's part stays in the forward's order before `main_proj`.
pub struct Captures<'a> {
    held: &'a [OnceCell<Tensor>],
    parts: Vec<Option<(&'a mut Tensor, &'a mut Tensor)>>,
    started: Vec<Started<'a>>,
}

impl<'a> Captures<'a> {
    /// Captures into `held`, writing the quantized means into `input` when there is one.
    pub fn new(held: &'a [OnceCell<Tensor>], input: Option<&'a mut MainInput>) -> Self {
        let count = held.len();
        let parts = match input {
            Some(input) => input.parts().into_iter().map(Some).collect(),
            None => (0..count).map(|_| None).collect(),
        };
        Self {
            held,
            parts,
            started: Vec::with_capacity(count.saturating_sub(1)),
        }
    }

    /// Holds `h`, the input of the layer in capture slot `slot`, and starts its part of
    /// `main_proj`'s input, or, for the last slot, leaves it to [`Captures::finish`].
    ///
    /// Errors when the slot was already captured.
    pub fn capture(&mut self, slot: usize, h: Tensor) -> Result<()> {
        let total = self.held.len();
        if self.held[slot].set(h).is_err() {
            return Err(Error::new(format!(
                "DSpark capture slot {slot} captured twice"
            )));
        }
        if slot + 1 == total {
            return Ok(());
        }
        let held: &'a [OnceCell<Tensor>] = self.held;
        if let (Some(h), Some((codes, scales))) = (held[slot].get(), self.parts[slot].take()) {
            self.started
                .push(start_stream_mean_quant(StreamMeanQuantArgs {
                    h,
                    part: slot,
                    parts: total,
                    codes,
                    scales,
                })?);
        }
        Ok(())
    }

    /// Writes the last capture's part in the forward's order and waits for the started parts,
    /// so `main_proj`'s input is complete ([`Dspark::combine_hidden`]).
    ///
    /// Errors when a slot with a part holds no capture.
    pub fn finish(mut self) -> Result<()> {
        let total = self.held.len();
        if total == 0 {
            return Ok(());
        }
        let last = total - 1;
        let held: &'a [OnceCell<Tensor>] = self.held;
        if let Some((codes, scales)) = self.parts[last].take() {
            let Some(h) = held[last].get() else {
                return Err(Error::new("DSpark's last target layer was not captured"));
            };
            launch_stream_mean_quant(StreamMeanQuantArgs {
                h,
                part: last,
                parts: total,
                codes,
                scales,
            })?;
        }
        if self.parts.iter().any(Option::is_some) {
            return Err(Error::new(format!(
                "DSpark captured {} of its {} target layers' inputs",
                held.iter().filter(|h| h.get().is_some()).count(),
                total,
            )));
        }
        self.started.drain(..).try_for_each(Started::wait)
    }
}

/// Draft-only pre-quantized MXFP8 copy of the target `lm_head` weight shard (`1×32` UE8M0
/// per-row scales pre-swizzled in NVIDIA `128×4` `VEC32_UE8M0` layout for `Mxfp8Gemm`).
/// Target verification always uses the exact BF16 `target_head` untouched, keeping speculative
/// decoding 100% lossless while halving draft `lm_head` weight bandwidth and logit traffic.
struct DraftHead {
    /// `[shard_vocab, hidden]` E4M3.
    codes: Tensor,
    /// `[ceil128(shard_vocab) * ceil4(hidden / 32)]` E8M0 (1D `Mxfp8Gemm::WEIGHT_SCALES`).
    scales: Tensor,
}

/// Complete 3-layer DSpark speculative drafter loaded from `mtp.{0,1,2}`.
pub struct Dspark {
    main_proj: BlockScaled,
    main_norm: RmsNorm,
    /// Stacked `[3 * head_dim, hidden]` FP8 `wkv` across the 3 drafter stages (with load-arranged
    /// `Mxfp8Gemm::WEIGHT_SCALES`), collapsing 3 context KV GEMMs into 1.
    wkv_all: Option<BlockScaled>,
    blocks: Vec<DraftBlock>,
    norm: RmsNorm,
    /// Optional draft-only MXFP8 copy of `head.weight` on Blackwell `sm_100+`.
    draft_head: Option<DraftHead>,
    /// The Markov head (`mtp.2.markov_head`): its `[vocab_size, dspark_markov_rank]` embedding
    /// whole, its head this TP rank's vocabulary shard; an FP32 chain.
    markov: Markov,
    /// Retained references to `markov_head.{embed, head}` (zero extra VRAM; deduplicated by
    /// `RetainedWeights`) for the fused Blackwell BF16-base multi-depth Markov chain.
    markov_embed: Tensor,
    markov_head_weight: Tensor,
    /// The target layers whose attention inputs `combine_hidden` reads, by capture slot.
    pub target_layers: TargetLayers,
    noise_token_id: usize,
    hidden_size: usize,
    /// The hyper-connection streams a captured layer input holds (`hc_mult`).
    hc_mult: usize,
    eps: f32,
    /// `[depths]` F32 on the device: the rates a verification accepts the drafts by
    /// (`Checkpoint::acceptance`).
    rates: Tensor,
    /// The rule a verification judges the drafts by (`Standard`, `Synthetic`, or `Block`).
    rule: Rule,
    /// How this drafter chooses each draft (`Argmax` or `Sampled`).
    drafting: Drafting,
    /// Whether a verification reads target distributions (`Rule::reads_distributions`).
    reads: bool,
    /// Whether this drafter keeps draft distributions (`Acceptance::keeps_distributions`).
    keeps: bool,
    /// The drafts a verification checks: the deployment's, at most `config.dspark.dspark_block_size`.
    drafts: usize,
    /// Packed MXFP8 window key stride in BF16 elements per drafter stage (`win_stride_bf16(head_dim)`).
    stage_stride: usize,
}

/// Target step inputs forwarded to [`Dspark::propose`] for drafting and optional stochastic
/// sampling (`Drafting::Sampled`).
pub(crate) struct ProposeStep<'a> {
    pub ids: &'a Tensor,
    pub positions: &'a Tensor,
    pub offsets: &'a Tensor,
    pub logits: &'a Tensor,
    pub following: &'a Tensor,
    pub sampling: &'a Tensor,
    pub draws: &'a Tensor,
}

impl Dspark {
    /// Opens the drafter at `weights`' `mtp.{0,1,2}`, whose verifications check `drafts` of its
    /// proposals (the deployment's, `Checkpoint::drafts`) and accept them as `acceptance` states
    /// (`Checkpoint::acceptance`: the rule, drafting mode, and rates).
    pub fn open(
        config: &Config,
        weights: &Weights<'_>,
        mesh: &DeviceMesh,
        plane_width: usize,
        drafts: usize,
        acceptance: &Acceptance,
    ) -> Result<Self> {
        let rule = acceptance.rule;
        let drafting = acceptance.drafting;
        let reads = rule.reads_distributions(drafting == Drafting::Sampled);
        let keeps = acceptance.keeps_distributions();
        let rates = &acceptance.rates;
        let dspark = &config.dspark;
        let n_layers = dspark.num_nextn_predict_layers;
        if n_layers == 0 {
            return Err(Error::new(
                "DSpark drafter requires num_nextn_predict_layers >= 1",
            ));
        }
        let stage_stride = win_stride_bf16(config.attention.head_dim);
        if n_layers * stage_stride > plane_width {
            return Err(Error::new(format!(
                "DSpark drafter has {n_layers} stages needing {} BF16 cols, exceeding single-plane width {plane_width}",
                n_layers * stage_stride
            )));
        }
        let max_drafts = dspark.dspark_block_size;
        if !(1..=MAX_DSPARK_BLOCK_SIZE).contains(&max_drafts) {
            return Err(Error::new(format!(
                "DSpark drafter expects dspark_block_size in 1..={MAX_DSPARK_BLOCK_SIZE}, got {max_drafts}"
            )));
        }
        if drafts == 0 || drafts > max_drafts {
            return Err(Error::new(format!(
                "DSpark drafter supports 1..={max_drafts} drafts (`dspark_block_size`), got {drafts}"
            )));
        }
        let target_layers =
            TargetLayers::new(&dspark.dspark_target_layer_ids, config.num_hidden_layers)?;

        let mtp = weights.at("mtp");
        let mtp0 = mtp.at(0);
        let mtp_last = mtp.at(n_layers - 1);
        let eps = config.rms_norm_eps;

        let blocks = (0..n_layers)
            .map(|stage| DraftBlock::new(config, mtp.at(stage), mesh, stage))
            .collect::<Result<Vec<_>>>()?;

        let hidden = config.hidden_size;
        let dim = config.attention.head_dim;
        let wkv_all = if n_layers == 3 && blocks.iter().all(|b| b.attn.wkv.is_fp8()) {
            let whole: AxisRuns<'_> = &[];
            let w0 = mtp.at(0).at("attn").with_dtype(DType::Fp8).at("wkv");
            let w1 = mtp.at(1).at("attn").with_dtype(DType::Fp8).at("wkv");
            let w2 = mtp.at(2).at("attn").with_dtype(DType::Fp8).at("wkv");
            let s0 = mtp.at(0).at("attn").with_dtype(DType::E8m0).at("wkv");
            let s1 = mtp.at(1).at("attn").with_dtype(DType::E8m0).at("wkv");
            let s2 = mtp.at(2).at("attn").with_dtype(DType::E8m0).at("wkv");
            let weight = Weights::concat(
                &[3 * dim, hidden],
                &[
                    (w0.at("weight"), whole),
                    (w1.at("weight"), whole),
                    (w2.at("weight"), whole),
                ],
            )?;
            let scale = Weights::concat(
                &[(3 * dim) / 32, hidden / 32],
                &[
                    (s0.at("scale"), whole),
                    (s1.at("scale"), whole),
                    (s2.at("scale"), whole),
                ],
            )?;
            let arranged = Weights::concat(
                &[(3 * dim) / 32, hidden / 32],
                &[
                    (s0.at("scale").layout(Mxfp8Gemm::WEIGHT_SCALES), whole),
                    (s1.at("scale").layout(Mxfp8Gemm::WEIGHT_SCALES), whole),
                    (s2.at("scale").layout(Mxfp8Gemm::WEIGHT_SCALES), whole),
                ],
            )?;
            let product_scale = arranged.reshape(&[arranged.shape().iter().product()])?;
            Some(BlockScaled::from_parts_arranged(
                weight,
                Some(scale),
                Some(product_scale),
            )?)
        } else {
            None
        };

        let split = mesh.tensor;
        let tp_ranks = split.parts.max(1) as usize;
        let tp_col = match tp_ranks {
            1 => Parallel::None,
            _ => Parallel::Column(split),
        };
        let draft_head = if capability_at_least(10, 0).unwrap_or(false)
            && hidden.is_multiple_of(32)
            && (tp_ranks == 1 || config.vocab_size.is_multiple_of(tp_ranks))
            && let Ok(head_bf16) = weights
                .at("head")
                .at("weight")
                .tensor(&[config.vocab_size, hidden], tp_col)
            && head_bf16.dtype() == DType::Bf16
            && head_bf16.len() > 16
            && head_bf16.len().is_multiple_of(128)
        {
            let shard_vocab = head_bf16.len();
            let mut codes = Tensor::new(&[shard_vocab, hidden], DType::Fp8);
            let mut scales = Tensor::new(
                &[shard_vocab.next_multiple_of(128) * (hidden / 32).next_multiple_of(4)],
                DType::E8m0,
            );
            call::<Quantize>(QuantizeArgs {
                x: &head_bf16,
                codes: &mut codes,
                scales: &mut scales,
            })?;
            Some(DraftHead { codes, scales })
        } else {
            None
        };

        let markov_rank = dspark.dspark_markov_rank;
        let markov_head = mtp_last.at("markov_head");
        let markov = Markov::new(
            (markov_head.at("embed"), markov_head.at("head")),
            (config.vocab_size, markov_rank),
            mesh.tensor,
        )?;
        let markov_embed = markov_head
            .at("embed")
            .at("weight")
            .tensor(&[config.vocab_size, markov_rank], Parallel::None)?;
        let markov_head_weight = markov_head
            .at("head")
            .at("weight")
            .tensor(&[config.vocab_size, markov_rank], tp_col)?;
        let norm = RmsNorm::new(mtp_last.at("norm"), hidden, eps)?;
        let rates = Tensor::host(rates, &[rates.len()])?.to_device(norm.weight())?;
        let main_in_width = target_layers.len() * hidden;

        Ok(Self {
            main_proj: BlockScaled::new(
                mtp0.with_dtype(DType::Fp8).at("main_proj"),
                main_in_width,
                hidden,
                Parallel::None,
            )?,
            main_norm: RmsNorm::new(mtp0.at("main_norm"), hidden, eps)?,
            wkv_all,
            blocks,
            norm,
            draft_head,
            markov,
            markov_embed,
            markov_head_weight,
            target_layers,
            noise_token_id: dspark.dspark_noise_token_id as usize,
            hidden_size: hidden,
            hc_mult: config.hyper.hc_mult,
            eps,
            rates,
            rule,
            drafting,
            reads,
            keeps,
            drafts,
            stage_stride,
        })
    }

    /// The drafts a verification checks after the token a request continues from.
    pub fn drafts(&self) -> usize {
        self.drafts
    }

    /// The rule a verification judges this drafter's proposals by (`AcceptArgs::rule`).
    pub fn rule(&self) -> Rule {
        self.rule
    }

    /// Whether verification reads target probability distributions (`Rule::reads_distributions`).
    pub fn reads(&self) -> bool {
        self.reads
    }

    /// Whether proposals keep draft probability distributions (`Acceptance::keeps_distributions`).
    pub fn keeps(&self) -> bool {
        self.keeps
    }

    /// The rates a verification accepts this drafter's proposals by, one a draft depth
    /// (`AcceptArgs::rates`).
    pub fn rates(&self) -> &Tensor {
        &self.rates
    }

    /// `main_proj`'s MXFP8 input for a step of `tokens` rows, which the captures fill one slice
    /// each as they are made ([`Captures`]); `None` where `main_proj` is BF16 or the device has
    /// no per-capture quantization, and [`Dspark::combine_hidden`] then concatenates the means
    /// after the last capture instead.
    pub fn main_input(&self, tokens: usize) -> Result<Option<MainInput>> {
        let hidden = self.hidden_size;
        let n_targets = self.target_layers.len();
        let total_dim = n_targets * hidden;
        if !self.main_proj.is_fp8()
            || self.hc_mult != 4
            || !hidden.is_multiple_of(1024)
            || !capability_at_least(10, 0)?
        {
            return Ok(None);
        }

        let codes = Tensor::temporary(&[tokens, total_dim], DType::Fp8);
        // Emit DeepGEMM MN-major U32 scales directly when `main_proj` dispatches to
        // `DeepGemmLinear` (eliminating `deepgemm_repack_sfa`), 128x4 swizzled E8M0 for
        // `Mxfp8Gemm` above 16 rows, or row-major E8M0 for small batches.
        let scales = if self.main_proj.uses_deepgemm(tokens)? {
            Tensor::temporary(&[total_dim / 128, tokens.next_multiple_of(128)], DType::U32)
        } else if tokens > 16 {
            Tensor::temporary(
                &[tokens.next_multiple_of(128) * (total_dim / 32).next_multiple_of(4)],
                DType::E8m0,
            )
        } else {
            Tensor::temporary(&[tokens, total_dim / 32], DType::E8m0)
        };
        // A handle of its own on the same elements for each capture's part: each part writes a
        // disjoint slice, and `main_proj` reads `codes` and `scales` after all parts are waited for.
        let alias = |t: &Tensor| t.reshape(&t.shape());
        let code_parts = (0..n_targets)
            .map(|_| alias(&codes))
            .collect::<Result<Vec<_>>>()?;
        let scale_parts = (0..n_targets)
            .map(|_| alias(&scales))
            .collect::<Result<Vec<_>>>()?;
        Ok(Some(MainInput {
            codes,
            scales,
            code_parts,
            scale_parts,
        }))
    }

    /// Combines the hyper-connection streams captured at the target layers into `main_x`
    /// `[tokens, hidden_size]` BF16 (`main_norm(main_proj(cat([h_k.mean for k])))`),
    /// `held[k]` the input of the layer in capture slot `k` ([`TargetLayers::slot`]). With
    /// `input` ([`Dspark::main_input`]), the captures already wrote the quantized means into it
    /// ([`Captures::finish`]), and only `main_proj` and the norm run here.
    ///
    /// Errors when a slot holds no capture.
    pub fn combine_hidden(
        &self,
        held: &[OnceCell<Tensor>],
        input: Option<&MainInput>,
    ) -> Result<Tensor> {
        let projected = if let Some(input) = input {
            self.main_proj
                .forward_quantized(&input.codes, &input.scales, 1, DType::Bf16)?
        } else {
            let expected = self.target_layers.len();
            let captures: Vec<&Tensor> = held.iter().filter_map(OnceCell::get).collect();
            if captures.len() != expected || held.len() != expected {
                return Err(Error::new(format!(
                    "DSpark captured {} of its {expected} target layers' inputs",
                    captures.len(),
                )));
            }
            let joined = if let [h0, h1, h2] = captures.as_slice() {
                let tokens = h0.len();
                let mut joined = Tensor::temporary(&[tokens, 3 * self.hidden_size], DType::Bf16);
                call::<StreamMeanCat>(StreamMeanCatArgs {
                    h0,
                    h1,
                    h2,
                    out: &mut joined,
                })?;
                joined
            } else {
                let means = captures
                    .iter()
                    .map(|h| h.mean(1))
                    .collect::<Result<Vec<_>>>()?;
                let refs: Vec<&Tensor> = means.iter().collect();
                layers::ops::concat(&refs, 1)?
            };
            if self.main_proj.is_fp8() {
                let (codes, scales) = quantize_swizzled(&joined)?;
                self.main_proj
                    .forward_quantized(&codes, &scales, 1, DType::Bf16)?
            } else {
                self.main_proj.forward(&joined, DType::Bf16)?
            }
        };
        self.main_norm.forward(&projected)
    }

    /// Runs DSpark inside `DeepseekV41::forward`: prepares next token ids and last-standing
    /// indices, writes context KV for all 3 stages, evaluates all 3 DSpark layers once on
    /// `[anchor, noise, noise]`, runs the 3-step Markov chain (greedy or lossless stochastic
    /// sampling per `Acceptance`), and returns `Proposal`.
    pub(crate) fn propose(
        &self,
        step: &ProposeStep<'_>,
        committed: (&Tensor, Option<&Tensor>),
        main_x: &Tensor,
        drafter: &mut Context,
        target: (&Embedding, &Head),
        shared: (&Streams, &Rope),
    ) -> Result<Proposal> {
        let (ids, positions, offsets) = (step.ids, step.positions, step.offsets);
        let (chosen_or_committed, commit) = committed;
        let (target_embed, target_head) = target;
        let (streams, rope) = shared;
        let tokens = ids.len();
        let rows = offsets.len().saturating_sub(1);
        let vocab = target_head.vocabulary();
        let vocab_cap = vocab.saturating_sub(1);
        let num_drafts = self.drafts;
        let sampled = self.drafting == Drafting::Sampled;
        if sampled {
            let draft_draws = step
                .draws
                .shape()
                .first()
                .map_or(0, |held| held.saturating_sub(2));
            if draft_draws < num_drafts {
                return Err(Error::new(format!(
                    "a sampled DSpark chain of {num_drafts} drafts from {draft_draws} draft draws a token"
                )));
            }
        }

        // 1. Bind the single-plane draft cache (`layer = 0`, `MARK = 16`, `width = 1216`): the mark
        //    raises the written flag of every page the step's tokens write, and the plane is a
        //    field of those pages, written at the drafter context's own slots.
        let key = main_x
            .narrow(1, 0, MARK)?
            .contiguous()?
            .reshape(&[tokens, 1, MARK])?;
        let (past, present) = drafter.split();
        // The step's own slots: the base writes each token at its own position.
        let unbound = Tensor::unbound();
        call::<KvWrite>(KvWriteArgs {
            key: &key,
            value: &key,
            past,
            present,
            layer: 0,
            lengths: &unbound,
            offsets: &unbound,
            queries: &unbound,
            slots: &unbound,
        })?;
        drop(key);

        let (_, present) = drafter.split();
        let lent = hlse::context::pages(present, 0, PLANE_FIELDS[0])?;
        let (mut draft_plane, draft_tables, draft_slots) = (lent.blocks, lent.tables, lent.slots);
        let page_size = draft_plane.shape()[1];

        // The next ids and each row's last standing index. The operator also resolves slots from
        // the draft tables; the writes take the base's slots of the drafter context instead.
        let mut next_ids = Tensor::temporary(&[tokens], DType::U32);
        let mut last = Tensor::temporary(&[rows], DType::U32);
        let mut resolved_slots = Tensor::temporary(&[tokens], DType::I64);
        call::<DsparkPrepareEntries>(DsparkPrepareEntriesArgs {
            ids,
            positions,
            offsets,
            tables: &draft_tables,
            chosen: chosen_or_committed,
            commit: commit.unwrap_or(ids),
            next_ids: &mut next_ids,
            last_idx: &mut last,
            draft_slots: &mut resolved_slots,
            vocab_cap,
            page_size,
            is_verify: usize::from(commit.is_some()),
        })?;

        drop(resolved_slots);

        // 2. Quantize `main_x` once (with 1D 128x4 pre-swizzled scales when `tokens > 16` on
        //    sm_100+), project context `wkv` (1 stacked GEMM when 3 FP8 stages), and write packed
        //    MXFP8 context keys into `draft_plane` in a single fused PDL CUDA launch.
        let (main_codes, main_scales) = quantize_swizzled(main_x)?;
        if let (Some(wkv_all), [b0, b1, b2]) = (&self.wkv_all, self.blocks.as_slice()) {
            let kv_all = wkv_all.forward_quantized(&main_codes, &main_scales, 1, DType::Bf16)?;
            drop((main_codes, main_scales));
            call::<DsparkWriteContextPacked>(DsparkWriteContextPackedArgs {
                kv_all: &kv_all,
                kv_norm0: &b0.attn.kv_norm,
                kv_norm1: &b1.attn.kv_norm,
                kv_norm2: &b2.attn.kv_norm,
                positions,
                freq: rope.plain_freq(),
                slots: &draft_slots,
                plane: &mut draft_plane,
                stage_stride: self.stage_stride,
                eps: self.eps,
            })?;
            drop(kv_all);
        } else if let [b0, b1, b2] = self.blocks.as_slice() {
            let kv0 = b0
                .attn
                .wkv
                .forward_quantized(&main_codes, &main_scales, 1, DType::Bf16)?;
            let kv1 = b1
                .attn
                .wkv
                .forward_quantized(&main_codes, &main_scales, 1, DType::Bf16)?;
            let kv2 = b2
                .attn
                .wkv
                .forward_quantized(&main_codes, &main_scales, 1, DType::Bf16)?;
            drop((main_codes, main_scales));
            call::<DsparkWriteContextAll>(DsparkWriteContextAllArgs {
                kv0: &kv0,
                kv1: &kv1,
                kv2: &kv2,
                kv_norm0: &b0.attn.kv_norm,
                kv_norm1: &b1.attn.kv_norm,
                kv_norm2: &b2.attn.kv_norm,
                positions,
                freq: rope.plain_freq(),
                slots: &draft_slots,
                plane: &mut draft_plane,
                stage_stride: self.stage_stride,
                eps: self.eps,
            })?;
            drop((kv0, kv1, kv2));
        } else {
            for (stage, block) in self.blocks.iter().enumerate() {
                let kv =
                    block
                        .attn
                        .wkv
                        .forward_quantized(&main_codes, &main_scales, 1, DType::Bf16)?;
                call::<DsparkWriteContext>(DsparkWriteContextArgs {
                    kv: &kv,
                    kv_norm: &block.attn.kv_norm,
                    positions,
                    freq: rope.plain_freq(),
                    slots: &draft_slots,
                    plane: &mut draft_plane,
                    stage_off: stage * self.stage_stride,
                    eps: self.eps,
                })?;
            }
            drop((main_codes, main_scales));
        }

        // 3. Build D-token draft blocks `[anchor, noise, ...]` per request and embed once.
        let mut anchor_ids = Tensor::temporary(&[rows], DType::U32);
        let mut anchor_pos = Tensor::temporary(&[rows], DType::I32);
        let mut block_ids = Tensor::temporary(&[rows * num_drafts], DType::U32);
        let mut block_pos = Tensor::temporary(&[rows * num_drafts], DType::I32);
        call::<DsparkBuildBlock>(DsparkBuildBlockArgs {
            ids: &next_ids,
            positions,
            last: &last,
            anchor_ids: &mut anchor_ids,
            anchor_pos: &mut anchor_pos,
            block_ids: &mut block_ids,
            block_pos: &mut block_pos,
            noise_id: self.noise_token_id,
            drafts: num_drafts,
        })?;
        drop((next_ids, last));

        let mut h = Some(streams.embed(target_embed, &block_ids)?);
        drop(block_ids);

        // 4. Forward through the 3 DSpark blocks once, fusing adjacent post+reduce+norm+quant
        //    and collapsing the final block directly into normalized (or MXFP8-quantized for the
        //    greedy draft `lm_head`) hidden states.
        let all_greedy = greedy(step.sampling);
        let use_sampled = sampled && (self.keeps || !all_greedy);
        let use_draft_head = !use_sampled && self.draft_head.is_some();
        // Derive rank-uniform DSpark MegaMoE active capacity from `compute::expert_capacity()`
        // when inside an `Axis::Experts` union (`cap * num_drafts`), or from local `rows *
        // num_drafts` outside a union (e.g. startup profiling), quantized to the tightest compact
        // tier <= `MEGA_MOE_MAX_TOKENS`.
        let dspark_cap = match hlse::compute::expert_capacity()? {
            Some(cap) => cap.saturating_mul(num_drafts).min(MEGA_MOE_MAX_TOKENS),
            None => (rows * num_drafts).min(MEGA_MOE_MAX_TOKENS),
        };
        let mega_max_tokens = mega_moe_step_max_tokens(dspark_cap);
        let draft_step = DraftStep {
            block_pos: &block_pos,
            anchor_pos: &anchor_pos,
            tables: &draft_tables,
            plane: &draft_plane,
            rope,
            drafts: num_drafts,
            mega_max_tokens,
        };
        let mut pre = None;
        let mut pre_input = None;
        let mut pre_attn_spread = None;
        let mut final_normalized = None;
        let mut final_quantized = None;
        for (idx, block) in self.blocks.iter().enumerate() {
            let cur_h = h
                .take()
                .ok_or_else(|| Error::new("missing draft block input streams"))?;
            let tail = match self.blocks.get(idx + 1) {
                Some(next_block) => DraftTail::NextNormQuant {
                    connection: &next_block.attn_connection,
                    norm: &next_block.attn_norm,
                    wq_kv_uses_deepgemm: next_block.attn.wq_kv.uses_deepgemm(cur_h.len())?,
                },
                None if use_draft_head => DraftTail::FinalNormQuant(&self.norm),
                None => DraftTail::FinalNorm(&self.norm),
            };
            match block.forward(
                cur_h,
                (pre, pre_input, pre_attn_spread),
                tail,
                streams,
                &draft_step,
            )? {
                DraftOut::Streams(streams) => {
                    let (next, spread, next_input, next_attn_spread) = *streams;
                    h = Some(next);
                    pre = Some(spread);
                    pre_input = Some(next_input);
                    pre_attn_spread = next_attn_spread;
                }
                DraftOut::Normalized(normed) => {
                    pre = None;
                    pre_input = None;
                    pre_attn_spread = None;
                    final_normalized = Some(normed);
                }
                DraftOut::NormalizedQuant(codes, scales) => {
                    pre = None;
                    pre_input = None;
                    pre_attn_spread = None;
                    final_quantized = Some((codes, scales));
                }
            }
        }
        drop(pre_input);
        drop((
            block_pos,
            anchor_pos,
            draft_tables,
            draft_plane,
            draft_slots,
        ));

        // 5. Project local vocab shards for all `rows * D` block tokens and run the D-step
        //    Markov chain (greedy argmax by default, or lossless stochastic sampling when
        //    `Drafting::Sampled`, retaining `[rows, D, vocab]` FP32 distributions when `keeps`).
        // The Markov head corrects the columns of the target head's shard: both split the
        // vocabulary over the tensor axis, `⌈vocab / ranks⌉` tokens a rank.
        let ranks = target_head.ranks();
        let first = target_head.rank() * vocab.div_ceil(ranks);
        if self.markov.shard().start != first {
            return Err(Error::new(format!(
                "the Markov head's shard {:?} is not the target head's, from token {first}",
                self.markov.shard()
            )));
        }

        // Fast greedy path on Blackwell: draft-only MXFP8 `lm_head` -> BF16 base logits + single-
        // call multi-depth L2-hot BF16 Markov chain writing `Proposal::{tokens, parents}` directly
        // when `tp = 1` (`ranks == 1`). Target verification stays exact BF16 (100% lossless).
        if let (Some(draft_head), Some((norm_codes, norm_scales))) =
            (&self.draft_head, final_quantized)
        {
            let shard_vocab = draft_head.codes.len();
            let can_bf16_chain = ranks == 1
                && supports_tcgen05_sm10x()?
                && self.markov_embed.width() == 256
                && self.markov_head_weight.width() == 256
                && self.markov_embed.dtype() == DType::Bf16
                && self.markov_head_weight.dtype() == DType::Bf16;
            if can_bf16_chain {
                let mut local_base =
                    Tensor::temporary(&[rows * num_drafts, shard_vocab], DType::Bf16);
                call::<Mxfp8Gemm>(Mxfp8GemmArgs {
                    codes: &norm_codes,
                    a_scale: &norm_scales,
                    weight: &draft_head.codes,
                    w_scale: &draft_head.scales,
                    groups: 1,
                    out: &mut local_base,
                })?;
                drop((norm_codes, norm_scales));

                let mut prop_tokens = Tensor::temporary(&[rows, num_drafts], DType::U32);
                let mut prop_parents = Tensor::temporary(&[rows, num_drafts], DType::I32);
                call::<DsparkMarkovChainBf16>(DsparkMarkovChainBf16Args {
                    embed: &self.markov_embed,
                    anchors: &anchor_ids,
                    head: &self.markov_head_weight,
                    base: &local_base,
                    tokens_out: &mut prop_tokens,
                    parents_out: &mut prop_parents,
                    columns: self.markov.shard().len(),
                    first,
                    drafts: num_drafts,
                })?;
                drop((local_base, anchor_ids));
                return Ok(Proposal::new(prop_tokens, prop_parents));
            }

            let mut local_base = Tensor::temporary(&[rows * num_drafts, shard_vocab], DType::F32);
            call::<Mxfp8Gemm>(Mxfp8GemmArgs {
                codes: &norm_codes,
                a_scale: &norm_scales,
                weight: &draft_head.codes,
                w_scale: &draft_head.scales,
                groups: 1,
                out: &mut local_base,
            })?;
            drop((norm_codes, norm_scales));
            let drafts =
                self.markov
                    .greedy(&local_base, &anchor_ids, num_drafts, |local_best| {
                        lamport_reduce_argmax(local_best, ranks, vocab)
                    })?;
            drop((local_base, anchor_ids));
            let mut prop_tokens = Tensor::temporary(&[rows, num_drafts], DType::U32);
            let mut prop_parents = Tensor::temporary(&[rows, num_drafts], DType::I32);
            pack_dspark_proposal(&drafts, &mut prop_tokens, &mut prop_parents, vocab_cap)?;
            return Ok(Proposal::new(prop_tokens, prop_parents));
        }

        let normalized = match final_normalized {
            Some(normed) => normed,
            None => {
                let cur_h = h.ok_or_else(|| Error::new("missing final draft streams"))?;
                let collapsed = streams.read(&cur_h, pre.as_ref())?;
                drop((cur_h, pre));
                self.norm.forward(&collapsed)?
            }
        };
        let local_base = target_head.local_project(&normalized)?;
        drop(normalized);

        let mut distributions = match self.keeps {
            true => Some(Tensor::temporary(&[rows, num_drafts, vocab], DType::F32)),
            false => None,
        };
        let drafts = if use_sampled {
            let mut temperatures = Tensor::temporary(&[rows], DType::F32);
            let mut uniforms = Tensor::temporary(&[num_drafts, rows], DType::F32);
            let mut unused_anchors = Tensor::temporary(&[rows], DType::U32);
            let mut unused_ids = Tensor::temporary(&[rows, num_drafts], DType::U32);
            let mut unused_pos = Tensor::temporary(&[rows, num_drafts], DType::I32);
            let mut unused_lengths = Tensor::temporary(&[rows], DType::U32);
            let mut unused_offsets = Tensor::temporary(&[rows + 1], DType::U32);
            let mut unused_queries = Tensor::temporary(&[rows], DType::U32);
            let mut unused_parents = Tensor::temporary(&[rows, num_drafts], DType::I32);
            let unbound = Tensor::unbound();
            call::<DraftBlockOp>(DraftBlockArgs {
                positions,
                offsets,
                logits: step.logits,
                chosen: chosen_or_committed,
                commit: commit.unwrap_or(&unbound),
                following: step.following,
                parameters: step.sampling,
                draws: step.draws,
                anchors: &mut unused_anchors,
                ids: &mut unused_ids,
                block_positions: &mut unused_pos,
                lengths: &mut unused_lengths,
                block_offsets: &mut unused_offsets,
                queries: &mut unused_queries,
                temperatures: &mut temperatures,
                uniforms: &mut uniforms,
                parents: &mut unused_parents,
                mask: self.noise_token_id,
                vocabulary: vocab,
            })?;
            drop((
                unused_anchors,
                unused_ids,
                unused_pos,
                unused_lengths,
                unused_offsets,
                unused_queries,
                unused_parents,
            ));
            let res = match distributions.as_mut() {
                Some(kept) => self.markov.sample(
                    &local_base,
                    &anchor_ids,
                    (&temperatures, &uniforms),
                    Some(kept),
                )?,
                None => self.markov.draw(
                    &local_base,
                    &anchor_ids,
                    (&temperatures, &uniforms),
                    |local_best| lamport_reduce_argmax(local_best, ranks, vocab),
                )?,
            };
            drop((temperatures, uniforms));
            res
        } else {
            self.markov
                .greedy(&local_base, &anchor_ids, num_drafts, |local_best| {
                    lamport_reduce_argmax(local_best, ranks, vocab)
                })?
        };
        drop((local_base, anchor_ids));

        // 6. Pack `[d0, ..., d_{D-1}]` into `Proposal { tokens: [rows, D] U32, parents: [rows, D] I32 }`.
        let mut prop_tokens = Tensor::temporary(&[rows, num_drafts], DType::U32);
        let mut prop_parents = Tensor::temporary(&[rows, num_drafts], DType::I32);
        pack_dspark_proposal(&drafts, &mut prop_tokens, &mut prop_parents, vocab_cap)?;

        let proposal = Proposal::new(prop_tokens, prop_parents);
        Ok(match distributions {
            Some(distributions) => proposal.drawn_from(distributions),
            None => proposal,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The checkpoint's own target layers: the last three of its 40.
    const LAYERS: usize = 40;

    #[test]
    fn target_layers_take_capture_slots_in_the_order_the_forward_reaches_them() {
        // The checkpoint's order does not change the slots: the forward reaches 37 first.
        for ids in [[37, 38, 39], [39, 37, 38]] {
            let targets = TargetLayers::new(&ids, LAYERS).unwrap();

            assert_eq!(
                [37, 38, 39].map(|layer| targets.slot(layer)),
                [Some(0), Some(1), Some(2)]
            );
            assert_eq!(targets.slot(36), None);
        }
    }

    #[test]
    fn target_layers_are_non_empty_distinct_layers_of_the_target() {
        for ids in [&[][..], &[37, 37, 39][..], &[38, 39, 40][..]] {
            assert!(
                TargetLayers::new(ids, LAYERS).is_err(),
                "{ids:?} was accepted"
            );
        }
        assert_eq!(TargetLayers::new(&[39], LAYERS).unwrap().len(), 1);
        assert_eq!(TargetLayers::new(&[37, 38], LAYERS).unwrap().len(), 2);
        assert_eq!(TargetLayers::new(&[0, 1, 39], LAYERS).unwrap().len(), 3);
        let four = TargetLayers::new(&[39, 36, 38, 37], LAYERS).unwrap();
        assert_eq!(four.len(), 4);
        assert_eq!(
            [36, 37, 38, 39].map(|layer| four.slot(layer)),
            [Some(0), Some(1), Some(2), Some(3)]
        );
    }

    #[test]
    fn acceptance_matrix_supports_all_rules_and_drafting_modes() {
        for (rule, drafting, expected_reads, expected_keeps) in [
            (Rule::Standard, Drafting::Argmax, false, false),
            (Rule::Standard, Drafting::Sampled, true, true),
            (Rule::Synthetic, Drafting::Argmax, false, false),
            (Rule::Synthetic, Drafting::Sampled, false, false),
            (Rule::Block, Drafting::Argmax, true, false),
            (Rule::Block, Drafting::Sampled, true, true),
        ] {
            let acceptance = Acceptance {
                rule,
                drafting,
                rates: if rule == Rule::Synthetic {
                    vec![0.8, 0.6, 0.4]
                } else {
                    Vec::new()
                },
            };
            assert_eq!(
                acceptance
                    .rule
                    .reads_distributions(acceptance.drafting == Drafting::Sampled),
                expected_reads
            );
            assert_eq!(acceptance.keeps_distributions(), expected_keeps);
        }
    }
}

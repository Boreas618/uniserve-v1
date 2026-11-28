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
//!     2. Builds the `D = 3` draft block `[anchor, noise, noise]` per request and runs all 3
//!        `DraftBlock`s ONCE with non-causal block attention over `[last 128 context, D block]`.
//!     3. Projects `target_head(norm(hc_pre(h)))` (`[rows * D, vocab]` FP32) and runs the 3-step
//!        Markov head chain (`mtp.2.markov_head.{embed, head}`) to produce `(d0, d1, d2)`.
//!     4. Packs `(d0, d1, d2)` into the step's `[rows, 3]` `Proposal`, which the forward
//!        returns with the target's tokens (`Outputs::propose`).

use evoserve::checkpoint::Selection;
use evoserve::compute::Started;
use evoserve::model::Proposal;
use evoserve::progress::{Acceptance, Rule};
use layers::nn::{Embedding, RmsNorm};
use layers::ops::{KvWrite, KvWriteArgs};
use layers::prelude::*;

use crate::attention::{Rope, WIN_STRIDE_BF16};
use crate::config::Config;
use crate::hyper::{Connection, NormQuant, Spread, Streams, lamport_reduce_argmax};
use crate::kernels::{
    DsparkAttend, DsparkAttendArgs, DsparkAttendInvQuant, DsparkAttendInvQuantArgs,
    DsparkBuildBlock, DsparkBuildBlockArgs, DsparkMarkovLocalArgmax, DsparkMarkovLocalArgmaxArgs,
    DsparkPackProposal3, DsparkPackProposal3Args, DsparkPrepareEntries, DsparkPrepareEntriesArgs,
    DsparkWriteContextAll, DsparkWriteContextAllArgs, RopeHeads, RopeHeadsArgs, RopeHeadsInvQuant,
    RopeHeadsInvQuantArgs, SplitQKvNorm, SplitQKvNormArgs, StreamMeanCat, StreamMeanCatArgs,
    StreamMeanCatQuant, StreamMeanCatQuantArgs,
};
use crate::linear::{BlockScaled, quantize_swizzled};
use crate::model::{Head, MARK};
use crate::moe::Experts;

/// Number of speculative draft tokens produced per verification step (`nextn = 3`).
pub const DRAFT_TOKENS: usize = 3;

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

impl DraftAttention {
    fn new(config: &Config, weights: Weights<'_>, mesh: &DeviceMesh, stage: usize) -> Result<Self> {
        let split = mesh.tensor;
        let parts = split.parts as usize;
        let (column, row) = match parts {
            1 => (Parallel::None, Parallel::None),
            _ => (Parallel::Column(split), Parallel::Row(split)),
        };

        let hidden = config.hidden_size;
        let dim = config.head_dim;
        let q_lora_rank = config.q_lora_rank;
        let total_heads = config.num_attention_heads;
        let total_groups = config.o_groups;
        let o_lora_rank = config.o_lora_rank;
        let fp8 = weights.with_dtype(DType::Fp8);
        let u8_weights = weights.with_dtype(DType::U8);

        let whole: Selection<'_> = &[];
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
                (u8_weights.at("wq_a").at("scale"), whole),
                (u8_weights.at("wkv").at("scale"), whole),
            ],
        )?;

        Ok(Self {
            wq_kv: BlockScaled::from_parts(wq_kv_weight, Some(wq_kv_scale))?,
            wkv: BlockScaled::new(fp8.at("wkv"), hidden, dim, Parallel::None)?,
            q_norm: weights
                .at("q_norm")
                .at("weight")
                .tensor(&[q_lora_rank], Parallel::None)?,
            wq_b: BlockScaled::new(fp8.at("wq_b"), q_lora_rank, total_heads * dim, column)?,
            kv_norm: weights
                .at("kv_norm")
                .at("weight")
                .tensor(&[dim], Parallel::None)?,
            wo_a: BlockScaled::new(
                fp8.at("wo_a"),
                total_heads * dim / total_groups,
                total_groups * o_lora_rank,
                column,
            )?,
            wo_b: BlockScaled::new(fp8.at("wo_b"), total_groups * o_lora_rank, hidden, row)?,
            sink: weights
                .with_dtype(DType::F32)
                .at("attn_sink")
                .tensor(&[total_heads], column)?,
            stage_off: stage * WIN_STRIDE_BF16,
            window: config.sliding_window,
            heads: config.num_attention_heads / parts,
            groups: config.o_groups / parts,
            head_dim: config.head_dim,
            q_lora_rank: config.q_lora_rank,
            eps: config.rms_norm_eps,
        })
    }

    fn reduces(&self) -> bool {
        self.wo_b.reduces()
    }

    /// Non-causal block attention over pre-quantized `(x_codes, x_scales)` for the
    /// `rows * DRAFT_TOKENS` draft tokens over the sliding window plus the block's own keys,
    /// returning this TP rank's pre-allreduce BF16 output. Invokes `before_out` right before
    /// `wo_b` (after `wo_a`) to preserve the `wo_b` -> Lamport PDL dependency edge.
    #[allow(clippy::too_many_arguments)]
    fn forward_quantized_local<F>(
        &self,
        x_codes: &Tensor,
        x_scales: &Tensor,
        block_pos: &Tensor,
        anchor_pos: &Tensor,
        draft_tables: &Tensor,
        draft_plane: &Tensor,
        rope: &Rope,
        before_out: F,
    ) -> Result<Tensor>
    where
        F: FnOnce() -> Result<()>,
    {
        let tokens = x_codes.len();
        let (heads, dim) = (self.heads, self.head_dim);
        let rotation = rope.of(false);

        let q_kv = self
            .wq_kv
            .forward_quantized(x_codes, x_scales, 1, DType::Bf16)?;
        let mut qr_codes = Tensor::temporary(&[tokens, self.q_lora_rank], DType::Fp8);
        let swizzle_qr_scales = tokens > 16
            && evoserve::compute::properties()?.capability >= (10, 0)
            && self.q_lora_rank == 1280
            && dim == 512
            && rotation.freq.len() == 32
            && self.wq_b.is_fp8();
        let mut qr_scales = if swizzle_qr_scales {
            Tensor::temporary(
                &[tokens.next_multiple_of(128) * (self.q_lora_rank / 32).next_multiple_of(4)],
                DType::U8,
            )
        } else {
            Tensor::temporary(&[tokens, self.q_lora_rank / 32], DType::U8)
        };
        let mut block_k_codes = Tensor::temporary(&[tokens, dim], DType::Fp8);
        let mut block_k_scales = Tensor::temporary(&[tokens, dim / 32], DType::U8);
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
        call::<RopeHeads>(RopeHeadsArgs {
            x: &mut query,
            positions: block_pos,
            rotation,
            quantize: false,
            inverse: false,
        })?;

        let mut att_codes = Tensor::temporary(&[tokens, heads * dim], DType::Fp8);
        let mut att_scales = Tensor::temporary(&[tokens, heads * dim / 32], DType::U8);
        if heads.is_multiple_of(16) && dim == 512 && DRAFT_TOKENS <= 64 {
            call::<DsparkAttendInvQuant>(DsparkAttendInvQuantArgs {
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
                drafts: DRAFT_TOKENS,
                scale: 1.0 / (dim as f32).sqrt(),
            })?;
            drop((query, block_k_codes, block_k_scales));
        } else {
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
                drafts: DRAFT_TOKENS,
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
            let (grp_codes, grp_scales) =
                self.wo_a
                    .forward_quantized_to_mxfp8(&att_codes, &att_scales, self.groups)?;
            drop((att_codes, att_scales));
            before_out()?;
            return self
                .wo_b
                .local_quantized_input(&grp_codes, &grp_scales, 1, DType::Bf16);
        }
        let grouped =
            self.wo_a
                .forward_quantized(&att_codes, &att_scales, self.groups, DType::Bf16)?;
        drop((att_codes, att_scales));
        before_out()?;
        self.wo_b.local(&grouped, 1, DType::Bf16)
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
    NextNormQuant(&'a RmsNorm),
    FinalNorm(&'a RmsNorm),
}

/// What a draft block hands the next: the streams, their spread and the next block's normalized
/// input (boxed, as `BlockOut`), or the final normalized rows.
enum DraftOut {
    Streams(Box<(Tensor, Spread, NormQuant)>),
    Normalized(Tensor),
}

impl DraftBlock {
    fn new(config: &Config, weights: Weights<'_>, mesh: &DeviceMesh, stage: usize) -> Result<Self> {
        let eps = config.rms_norm_eps;
        let hidden = config.hidden_size;
        let experts = config.dspark_n_routed_experts.unwrap_or(128);
        let top = config.dspark_num_experts_per_tok.unwrap_or(3);
        Ok(Self {
            attn_connection: Connection::new(&weights, "hc_attn", config.hc_mult, hidden)?,
            attn_norm: RmsNorm::new(weights.at("attn_norm"), hidden, eps)?,
            attn: DraftAttention::new(config, weights.at("attn"), mesh, stage)?,
            ffn_connection: Connection::new(&weights, "hc_ffn", config.hc_mult, hidden)?,
            ffn_norm: RmsNorm::new(weights.at("ffn_norm"), hidden, eps)?,
            ffn: Experts::new_with(config, weights.at("ffn"), mesh, experts, top)?,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn forward(
        &self,
        h: Tensor,
        pre: Option<Spread>,
        pre_input: Option<NormQuant>,
        tail: DraftTail<'_>,
        streams: &Streams,
        block_pos: &Tensor,
        anchor_pos: &Tensor,
        draft_tables: &Tensor,
        draft_plane: &Tensor,
        rope: &Rope,
    ) -> Result<DraftOut> {
        let sm100 = evoserve::compute::properties()?.capability >= (10, 0);
        let swizzle_wq_kv =
            sm100 && h.len() > 16 && h.width().is_multiple_of(32) && self.attn.wq_kv.is_fp8();
        let mut attn_spread = streams.spread(&self.attn_connection, &h)?;
        let attn_started =
            streams.start_spread(&self.attn_connection, &h, &mut attn_spread)?;
        let (x, x_codes, x_scales) = match pre_input {
            Some(inp) => inp,
            None => streams.read_norm_quant_opts(
                &h,
                pre.as_ref(),
                &self.attn_norm,
                sm100,
                swizzle_wq_kv,
            )?,
        };
        drop((pre, x));
        let mut f = self.attn.forward_quantized_local(
            &x_codes,
            &x_scales,
            block_pos,
            anchor_pos,
            draft_tables,
            draft_plane,
            rope,
            move || attn_started.map_or(Ok(()), Started::wait),
        )?;
        drop((x_codes, x_scales));
        let (h, x, x_codes, x_scales) = streams.all_reduce_write_and_read_norm_quant(
            &mut f,
            &h,
            &attn_spread,
            &self.ffn_norm,
            self.attn.reduces(),
        )?;
        drop((f, attn_spread));

        let mut ffn_spread = streams.spread(&self.ffn_connection, &h)?;
        let ffn_started = streams.start_spread(&self.ffn_connection, &h, &mut ffn_spread)?;
        let mut f = self
            .ffn
            .forward_quantized_local(&x, &x_codes, &x_scales, move || {
                ffn_started.map_or(Ok(()), Started::wait)
            })?;
        drop((x, x_codes, x_scales));
        match tail {
            DraftTail::NextNormQuant(next_norm) => {
                let (h_next, nx, nc, ns) = streams.all_reduce_write_and_read_norm_quant_opts(
                    &mut f,
                    &h,
                    &ffn_spread,
                    next_norm,
                    self.ffn.reduces(),
                    sm100,
                    swizzle_wq_kv,
                )?;
                Ok(DraftOut::Streams(Box::new((h_next, ffn_spread, (nx, nc, ns)))))
            }
            DraftTail::FinalNorm(final_norm) => {
                let normalized = streams.all_reduce_write_and_read_norm(
                    &mut f,
                    &h,
                    &ffn_spread,
                    final_norm,
                    self.ffn.reduces(),
                )?;
                Ok(DraftOut::Normalized(normalized))
            }
        }
    }
}

/// The target layers whose attention inputs the drafter reads.
pub const TARGET_LAYERS: usize = 3;

/// The checkpoint's `dspark_target_layer_ids`, validated against the target and bound to the
/// drafter's capture slots.
///
/// `main_proj` reads the captures concatenated in the order the target's forward reaches their
/// layers: the reference `Transformer.forward` appends a layer's stream mean as it passes the
/// layer. Slot `k` therefore holds the `k`-th lowest target layer, whatever order the checkpoint
/// lists the layers in. Each layer is captured once, so the layers are distinct, and each is a
/// layer of the target.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TargetLayers([usize; TARGET_LAYERS]);

impl TargetLayers {
    /// Binds `ids` (`dspark_target_layer_ids`) to capture slots for a target of `layers` layers.
    ///
    /// Errors when `ids` does not name exactly [`TARGET_LAYERS`] layers, names a layer twice, or
    /// names a layer at or past `layers`.
    pub fn new(ids: &[usize], layers: usize) -> Result<Self> {
        let Ok(mut slots) = <[usize; TARGET_LAYERS]>::try_from(ids) else {
            return Err(Error::new(format!(
                "DSpark expects {TARGET_LAYERS} target layers, got {ids:?}"
            )));
        };

        // Ascending: the order the target's forward captures them in.
        slots.sort_unstable();
        if slots.windows(2).any(|pair| pair[0] == pair[1]) {
            return Err(Error::new(format!(
                "DSpark target layers {ids:?} name a layer twice"
            )));
        }
        if slots[TARGET_LAYERS - 1] >= layers {
            return Err(Error::new(format!(
                "DSpark target layers {ids:?} name a layer past the target's {layers}"
            )));
        }
        Ok(Self(slots))
    }

    /// The capture slot of target layer `layer`, `None` for a layer the drafter does not read.
    pub fn slot(&self, layer: usize) -> Option<usize> {
        self.0.iter().position(|target| *target == layer)
    }
}

/// Complete 3-layer DSpark speculative drafter loaded from `mtp.{0,1,2}`.
pub struct Dspark {
    main_proj: BlockScaled,
    main_norm: RmsNorm,
    blocks: Vec<DraftBlock>,
    norm: RmsNorm,
    /// `[vocab_size, dspark_markov_rank]` BF16; indexed directly by fused Markov argmax so the
    /// target's `Embedding` remains the sole model embedding table observed by `ShapeHost`.
    markov_embed: Tensor,
    /// `[local_vocab, dspark_markov_rank]` BF16: this TP rank's `markov_head.head.weight` shard.
    markov_weight: Tensor,
    /// The target layers whose attention inputs `combine_hidden` reads, by capture slot.
    pub target_layers: TargetLayers,
    noise_token_id: usize,
    hidden_size: usize,
    eps: f32,
    /// `[depths]` F32 on the device: the rates a verification accepts the drafts by
    /// (`Checkpoint::acceptance`).
    rates: Tensor,
    /// The rule a verification judges the drafts by: the target's choices, or the synthetic
    /// rates.
    rule: Rule,
    /// The drafts a verification checks: the deployment's, at most the [`DRAFT_TOKENS`] a
    /// proposal holds.
    drafts: usize,
}

impl Dspark {
    /// Opens the drafter at `weights`' `mtp.{0,1,2}`, whose verifications check `drafts` of its
    /// proposals (the deployment's, `Checkpoint::drafts`) and accept them as `acceptance` states
    /// (`Checkpoint::acceptance`: the rule, and its rates, one a draft depth).
    ///
    /// # Errors
    ///
    /// Among others, an acceptance that reads distributions, which this drafter's argmax
    /// proposals and the target's choices do not state (`Acceptance::by_choices`).
    pub fn open(
        config: &Config,
        weights: &Weights<'_>,
        mesh: &DeviceMesh,
        drafts: usize,
        acceptance: &Acceptance,
    ) -> Result<Self> {
        let rule = acceptance.by_choices()?;
        let rates = &acceptance.rates;
        let n_layers = config.num_nextn_predict_layers.unwrap_or(0);
        if n_layers != 3 {
            return Err(Error::new(format!(
                "DSpark drafter expects 3 MTP layers, got {n_layers}"
            )));
        }
        let target_layers =
            TargetLayers::new(&config.dspark_target_layer_ids, config.num_hidden_layers)?;

        let mtp = weights.at("mtp");
        let mtp0 = mtp.at(0);
        let mtp2 = mtp.at(n_layers - 1);
        let eps = config.rms_norm_eps;

        let blocks = (0..n_layers)
            .map(|stage| DraftBlock::new(config, mtp.at(stage), mesh, stage))
            .collect::<Result<Vec<_>>>()?;

        let split = mesh.tensor;
        let ranks = split.parts as usize;
        let hidden = config.hidden_size;
        let markov_rank = config.dspark_markov_rank.unwrap_or(256);
        let markov_parallel = match ranks {
            1 => Parallel::None,
            _ => Parallel::Column(split),
        };
        let markov_weight = mtp2
            .at("markov_head")
            .at("head")
            .at("weight")
            .tensor(&[config.vocab_size, markov_rank], markov_parallel)?;

        let markov_embed = mtp2
            .at("markov_head")
            .at("embed")
            .at("weight")
            .tensor(&[config.vocab_size, markov_rank], Parallel::None)?;
        let rates = Tensor::host(rates, &[rates.len()])?.to_device(&markov_embed)?;

        Ok(Self {
            main_proj: BlockScaled::new(
                mtp0.with_dtype(DType::Fp8).at("main_proj"),
                3 * hidden,
                hidden,
                Parallel::None,
            )?,
            main_norm: RmsNorm::new(mtp0.at("main_norm"), hidden, eps)?,
            blocks,
            norm: RmsNorm::new(mtp2.at("norm"), hidden, eps)?,
            markov_embed,
            markov_weight,
            target_layers,
            noise_token_id: config.dspark_noise_token_id.unwrap_or(128799) as usize,
            hidden_size: hidden,
            eps,
            rates,
            rule,
            drafts: drafts.min(DRAFT_TOKENS),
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

    /// The rates a verification accepts this drafter's proposals by, one a draft depth
    /// (`AcceptArgs::rates`).
    pub fn rates(&self) -> &Tensor {
        &self.rates
    }

    /// Combines the hyper-connection streams captured at the target layers into `main_x`
    /// `[tokens, hidden_size]` BF16 (`main_norm(main_proj(cat([h0.mean, h1.mean, h2.mean])))`),
    /// `captured[k]` the input of the layer in capture slot `k` ([`TargetLayers::slot`]).
    ///
    /// Errors when a slot holds no capture.
    pub fn combine_hidden(&self, captured: &[Option<Tensor>; TARGET_LAYERS]) -> Result<Tensor> {
        let [Some(h0), Some(h1), Some(h2)] = captured else {
            return Err(Error::new(format!(
                "DSpark captured {} of its target layers' inputs",
                captured.iter().flatten().count()
            )));
        };
        let tokens = h0.len();
        let projected = if self.main_proj.is_fp8() {
            let mut codes = Tensor::temporary(&[tokens, 3 * self.hidden_size], DType::Fp8);
            let swizzle_scales = tokens > 16
                && evoserve::compute::properties()?.capability >= (10, 0)
                && h0.shape()[1] == 4
                && self.hidden_size.is_multiple_of(32);
            let mut scales = if swizzle_scales {
                Tensor::temporary(
                    &[tokens.next_multiple_of(128)
                        * (3 * self.hidden_size / 32).next_multiple_of(4)],
                    DType::U8,
                )
            } else {
                Tensor::temporary(&[tokens, 3 * self.hidden_size / 32], DType::U8)
            };
            call::<StreamMeanCatQuant>(StreamMeanCatQuantArgs {
                h0,
                h1,
                h2,
                codes: &mut codes,
                scales: &mut scales,
            })?;
            self.main_proj
                .forward_quantized(&codes, &scales, 1, DType::Bf16)?
        } else {
            let mut joined = Tensor::temporary(&[tokens, 3 * self.hidden_size], DType::Bf16);
            call::<StreamMeanCat>(StreamMeanCatArgs {
                h0,
                h1,
                h2,
                out: &mut joined,
            })?;
            self.main_proj.forward(&joined, DType::Bf16)?
        };
        self.main_norm.forward(&projected)
    }

    /// Runs DSpark inside `DeepseekV41::forward`: prepares next token ids and last-standing
    /// indices, writes context KV for all 3 stages, evaluates all 3 DSpark layers once on
    /// `[anchor, noise, noise]`, runs the 3-step Markov chain, and returns `Proposal`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn propose(
        &self,
        ids: &Tensor,
        positions: &Tensor,
        offsets: &Tensor,
        chosen_or_committed: &Tensor,
        commit: Option<&Tensor>,
        main_x: &Tensor,
        drafter: &mut Context,
        target_embed: &Embedding,
        target_head: &Head,
        streams: &Streams,
        rope: &Rope,
    ) -> Result<Proposal> {
        let tokens = ids.len();
        let rows = offsets.len().saturating_sub(1);
        let vocab = target_head.vocabulary();
        let vocab_cap = vocab.saturating_sub(1);

        // 1. Bind the single-plane draft cache (`layer = 0`, `MARK = 16`, `width = 1216`): the mark
        //    raises the written flag of every page the step's tokens write, and the plane is a
        //    field of those pages, written at the drafter context's own slots.
        let key = main_x
            .narrow(1, 0, MARK)?
            .contiguous()?
            .reshape(&[tokens, 1, MARK])?;
        let (past, present) = drafter.split();
        call::<KvWrite>(KvWriteArgs {
            key: &key,
            value: &key,
            past,
            present,
            layer: 0,
        })?;
        drop(key);

        let (_, present) = drafter.split();
        let lent = evoserve::context::pages(present, 0, crate::model::PLANE_FIELDS[0])?;
        let (mut draft_plane, draft_tables, draft_slots) = (lent.blocks, lent.tables, lent.slots);
        let page_size = draft_plane.shape()[1];

        // The next ids and each row's last standing index. The operator also resolves slots from
        // the draft tables; the writes take the base's slots of the drafter context instead.
        let mut next_ids = Tensor::temporary(&[tokens], DType::U32);
        let mut last = Tensor::temporary(&[rows], DType::U32);
        let mut resolved_slots = Tensor::temporary(&[tokens], DType::U32);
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
        //    sm_100+), project the 3 retained stage `wkv` weights, and write packed MXFP8 context
        //    keys for all 3 stages in a single PDL CUDA launch (hot-update safe: reuses exact
        //    boot-opened `wkv` and `kv_norm` tensors without new `Weights::concat`).
        let (main_codes, main_scales) = quantize_swizzled(main_x)?;
        let kv0 = self.blocks[0]
            .attn
            .wkv
            .forward_quantized(&main_codes, &main_scales, 1, DType::Bf16)?;
        let kv1 = self.blocks[1]
            .attn
            .wkv
            .forward_quantized(&main_codes, &main_scales, 1, DType::Bf16)?;
        let kv2 = self.blocks[2]
            .attn
            .wkv
            .forward_quantized(&main_codes, &main_scales, 1, DType::Bf16)?;
        drop((main_codes, main_scales));
        call::<DsparkWriteContextAll>(DsparkWriteContextAllArgs {
            kv0: &kv0,
            kv1: &kv1,
            kv2: &kv2,
            kv_norm0: &self.blocks[0].attn.kv_norm,
            kv_norm1: &self.blocks[1].attn.kv_norm,
            kv_norm2: &self.blocks[2].attn.kv_norm,
            positions,
            freq: rope.plain_freq(),
            slots: &draft_slots,
            plane: &mut draft_plane,
            stage_stride: WIN_STRIDE_BF16,
            eps: self.eps,
        })?;
        drop((kv0, kv1, kv2));

        // 3. Build D-token draft blocks `[anchor, noise, noise]` per request and embed once.
        let mut anchor_ids = Tensor::temporary(&[rows], DType::U32);
        let mut anchor_pos = Tensor::temporary(&[rows], DType::I32);
        let mut block_ids = Tensor::temporary(&[rows * DRAFT_TOKENS], DType::U32);
        let mut block_pos = Tensor::temporary(&[rows * DRAFT_TOKENS], DType::I32);
        call::<DsparkBuildBlock>(DsparkBuildBlockArgs {
            ids: &next_ids,
            positions,
            last: &last,
            anchor_ids: &mut anchor_ids,
            anchor_pos: &mut anchor_pos,
            block_ids: &mut block_ids,
            block_pos: &mut block_pos,
            noise_id: self.noise_token_id,
            drafts: DRAFT_TOKENS,
        })?;
        drop((next_ids, last));

        let embedded = target_embed.forward(&block_ids)?;
        drop(block_ids);
        let mut h = Some(streams.expand(&embedded)?);
        drop(embedded);

        // 4. Forward through the 3 DSpark blocks once, fusing adjacent post+reduce+norm+quant
        //    and collapsing the final block directly into normalized hidden states.
        let mut pre = None;
        let mut pre_input = None;
        let mut final_normalized = None;
        for (idx, block) in self.blocks.iter().enumerate() {
            let tail = match self.blocks.get(idx + 1) {
                Some(next_block) => DraftTail::NextNormQuant(&next_block.attn_norm),
                None => DraftTail::FinalNorm(&self.norm),
            };
            let cur_h = h
                .take()
                .ok_or_else(|| Error::new("missing draft block input streams"))?;
            match block.forward(
                cur_h,
                pre,
                pre_input,
                tail,
                streams,
                &block_pos,
                &anchor_pos,
                &draft_tables,
                &draft_plane,
                rope,
            )? {
                DraftOut::Streams(streams) => {
                    let (next, spread, next_input) = *streams;
                    h = Some(next);
                    pre = Some(spread);
                    pre_input = Some(next_input);
                }
                DraftOut::Normalized(normed) => {
                    pre = None;
                    pre_input = None;
                    final_normalized = Some(normed);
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

        // 5. Project local vocab shards for all `rows * D` block tokens and run the 3-step
        //    distributed local-top-1 Markov chain (gathers 8 B/row instead of 397 MB/step).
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

        let ranks = target_head.ranks();
        let rank = target_head.rank();
        let shard_step = vocab.div_ceil(ranks);
        let rank_base = rank * shard_step;
        let valid_cols = shard_step.min(vocab.saturating_sub(rank_base));

        let mut drafts: Vec<Tensor> = Vec::with_capacity(DRAFT_TOKENS);
        for step in 0..DRAFT_TOKENS {
            let prev: &Tensor = match step {
                0 => &anchor_ids,
                _ => &drafts[step - 1],
            };
            let mut local_best = Tensor::temporary(&[rows, 2], DType::I32);
            call::<DsparkMarkovLocalArgmax>(DsparkMarkovLocalArgmaxArgs {
                markov_embed: &self.markov_embed,
                prev_ids: prev,
                markov_weight: &self.markov_weight,
                local_base: &local_base,
                out_best: &mut local_best,
                valid_cols,
                rank_base,
                step,
                drafts: DRAFT_TOKENS,
            })?;

            let next_tok = lamport_reduce_argmax(&local_best, ranks, vocab)?;
            drafts.push(next_tok);
        }
        drop((local_base, anchor_ids));

        // 6. Pack `[d0, d1, d2]` into `Proposal { tokens: [rows, 3] U32, parents: [rows, 3] I32 }`.
        let mut prop_tokens = Tensor::temporary(&[rows, DRAFT_TOKENS], DType::U32);
        let mut prop_parents = Tensor::temporary(&[rows, DRAFT_TOKENS], DType::I32);
        call::<DsparkPackProposal3>(DsparkPackProposal3Args {
            d0: &drafts[0],
            d1: &drafts[1],
            d2: &drafts[2],
            tokens_out: &mut prop_tokens,
            parents_out: &mut prop_parents,
            vocab_cap,
        })?;

        Ok(Proposal {
            tokens: prop_tokens,
            parents: prop_parents,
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
    fn target_layers_are_three_distinct_layers_of_the_target() {
        for ids in [
            &[37, 38][..],
            &[36, 37, 38, 39][..],
            &[37, 37, 39][..],
            &[38, 39, 40][..],
        ] {
            assert!(
                TargetLayers::new(ids, LAYERS).is_err(),
                "{ids:?} was accepted"
            );
        }
        assert!(TargetLayers::new(&[0, 1, 39], LAYERS).is_ok());
    }
}

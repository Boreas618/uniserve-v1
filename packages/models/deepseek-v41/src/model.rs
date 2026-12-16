//! The model: open, declare, next, forward (target backbone + optional DSpark speculative drafter).

use std::cell::{OnceCell, RefCell};

use hlse::compute::{Started, collective};
use hlse::context::AxisRange;
use layers::nn::{Embedding, RmsNorm, distribution, sample};
use layers::ops::{Accept, AcceptArgs, KEYS, KvWrite, KvWriteArgs, VALUES};
use layers::prelude::*;
use layers::step::{VERIFY, greedy, next_step};

use crate::attention::{Attention, AttentionMetadata, MARK, PLANE_FIELDS, PlaneMap, Rope};
use crate::config::Config;
use crate::dspark::{Captures, Dspark, ProposeStep};
use crate::engram::{Engram, EngramPlan, Hashing, exchange_engram_lookups};
use crate::hyper::{Connection, HcMixes, NormQuant, Streams};
use crate::kernels::{
    ENGRAM_LATE_LEAD, MEGA_MOE_MAX_TOKENS, MEGA_MOE_STAGED_ACTS, MEGA_MOE_STAGED_TOPK,
    MegaMoeInputOffsets, capability_at_least, engram_sym_exchange_buffer,
    launch_engram_sym_exchange, mega_moe_step_max_tokens, start_engram_sym_exchange,
};
use crate::linear::{BlockScaled, Head};
use crate::moe::Experts;

/// What one request keeps on the device:
/// - `rows`: 16-plane compact MXFP8/NVFP4 target KV + index key context (`39,936 B/pos`).
/// - `drafter`: the 1-plane DSpark 3-stage MXFP8 context (`2,496 B/pos`, sharing `span = 16`),
///   the draft cache, declared when the checkpoint carries the drafter, whether or not the
///   deployment speculates.
///
/// Both hold the model's own encoding in BF16 containers (`Context::encoded`): a cache element
/// type other than BF16 (`kv_cache_config.dtype`) would change the widths its kernels address.
pub struct DeepseekV41State {
    pub rows: Context,
    pub drafter: Option<Context>,
}

impl Contexts for DeepseekV41State {
    fn named(&mut self) -> Vec<(&'static str, &mut Context)> {
        let mut contexts = vec![("rows", &mut self.rows)];
        if let Some(drafter) = &mut self.drafter {
            contexts.push(("drafter", drafter));
        }
        contexts
    }
}

struct Block {
    engram: Option<Engram>,
    attn_connection: Connection,
    attn_norm: RmsNorm,
    attn: Attention,
    ffn_connection: Connection,
    ffn_norm: RmsNorm,
    ffn: Experts,
}

/// Mutable stream state carried between backbone blocks during one forward pass.
struct StreamCarry {
    h: Option<Tensor>,
    pre: Option<HcMixes>,
    pre_input: Option<NormQuant>,
    pre_attn_spread: Option<HcMixes>,
    final_normalized: Option<Tensor>,
    mega_max_tokens: usize,
}

impl StreamCarry {
    fn new(h: Tensor) -> Self {
        Self {
            h: Some(h),
            pre: None,
            pre_input: None,
            pre_attn_spread: None,
            final_normalized: None,
            mega_max_tokens: MEGA_MOE_MAX_TOKENS,
        }
    }

    fn take_h(&mut self) -> Result<Tensor> {
        self.h
            .take()
            .ok_or_else(|| Error::new("missing block input streams"))
    }

    fn h_ref(&self) -> Result<&Tensor> {
        self.h
            .as_ref()
            .ok_or_else(|| Error::new("missing block input streams"))
    }

    fn apply(&mut self, out: BlockOut) {
        match out {
            BlockOut::Streams(streams) => {
                let (next, spread, next_input, next_attn_spread) = *streams;
                self.h = Some(next);
                self.pre = Some(spread);
                self.pre_input = next_input;
                self.pre_attn_spread = next_attn_spread;
            }
            BlockOut::Normalized(normed) => {
                self.pre = None;
                self.pre_input = None;
                self.pre_attn_spread = None;
                self.final_normalized = Some(normed);
            }
        }
    }

    fn finish(self, streams: &Streams, norm: &RmsNorm) -> Result<Tensor> {
        match self.final_normalized {
            Some(normed) => Ok(normed),
            None => {
                let cur_h = self.h.ok_or_else(|| Error::new("missing final streams"))?;
                let x = streams.read(&cur_h, self.pre.as_ref())?;
                drop((cur_h, self.pre));
                norm.forward(&x)
            }
        }
    }
}

/// Output of [`Block::forward_attn`] handed to [`Block::forward_ffn`]: the post-attention residual
/// streams and the normalized/quantized FFN input (or pre-staged MegaMoE symmetric buffer when
/// `hc_post_reduce_norm_quant` wrote activations/scales directly into `sym.unicast`).
struct AttnOut {
    h_mid: Tensor,
    x: Tensor,
    x_codes: Tensor,
    x_scales: Tensor,
    mega_staged: Option<(collective::Symmetric, MegaMoeInputOffsets)>,
    ffn_spread: Option<HcMixes>,
}

/// Optional Engram input for a block: already collected from the symmetric mailbox, pre-exchanged
/// lookup rows (`DEP`), raw n-gram hashes for the inline fallback path, or none on non-Engram
/// blocks.
enum EngramInput<'a> {
    None,
    Ready(Tensor),
    Lookup(&'a Tensor),
    Hashes(&'a Tensor),
}

enum BlockTail<'a> {
    NextNormQuant {
        norm: &'a RmsNorm,
        connection: &'a Connection,
        needs_bf16_x: bool,
        wq_kv_uses_deepgemm: bool,
    },
    FinalNorm(&'a RmsNorm),
    PostOnly,
}

/// What a block hands the next: the streams, their spread and the next block's normalized
/// input when it computed it (boxed: three tensors and a spread against the final norm's one), or
/// the final normalized rows.
enum BlockOut {
    Streams(Box<(Tensor, HcMixes, Option<NormQuant>, Option<HcMixes>)>),
    Normalized(Tensor),
}

/// Whether single-group `wq_kv` (`[tokens, hidden]` BF16) dispatches to cuBLASLt `Mxfp8Gemm` on
/// `sm_100+` (`tokens > 16`) and can consume 1D `128x4` pre-swizzled `VEC32_UE8M0` scales directly
/// without a standalone `swizzle_a_scale` launch.
fn preswizzle_wq_kv(tokens: usize, width: usize, sm100: bool) -> bool {
    sm100 && tokens > 16 && width.is_multiple_of(32)
}

impl Block {
    #[allow(clippy::too_many_arguments)]
    fn forward_attn(
        &self,
        h: &Tensor,
        pre: (Option<HcMixes>, Option<NormQuant>, Option<HcMixes>),
        engram: EngramInput<'_>,
        streams: &Streams,
        lent: &mut AttentionMetadata<'_>,
        mega_max_tokens: usize,
        inline_attn_spread: bool,
    ) -> Result<AttnOut> {
        let (pre_spread, pre_input, pre_attn_spread) = pre;
        let sm100 = capability_at_least(10, 0).unwrap_or(false);
        let engram_h = match (engram, &self.engram) {
            (EngramInput::Ready(out), _) => Some(out),
            (EngramInput::Lookup(rows), Some(engram)) => Some(engram.forward_from_lookup(h, rows)?),
            (EngramInput::Hashes(hashes), Some(engram)) => Some(engram.forward(h, hashes)?),
            _ => None,
        };
        let h_in = engram_h.as_ref().unwrap_or(h);

        let (mut attn_spread, precomputed_attn_spread) = match (engram_h.is_none(), pre_attn_spread)
        {
            (true, Some(spread)) => (spread, true),
            _ if inline_attn_spread => (streams.spread_inline(&self.attn_connection, h_in)?, true),
            _ => (streams.spread(&self.attn_connection, h_in)?, false),
        };
        let attn_started = if precomputed_attn_spread {
            None
        } else {
            streams.start_spread(&self.attn_connection, h_in, &mut attn_spread)?
        };
        let inp: NormQuant = match (engram_h.is_none(), pre_input) {
            (true, Some(inp)) => inp,
            _ => {
                let mn_major_wq_kv = sm100 && self.attn.wq_kv_uses_deepgemm(h_in.len())?;
                let swizzle = !mn_major_wq_kv && preswizzle_wq_kv(h_in.len(), h_in.width(), sm100);
                let skip_x_out = sm100 && !self.attn.needs_bf16_x();
                streams.read_norm_quant_with_layout(
                    h_in,
                    pre_spread.as_ref(),
                    &self.attn_norm,
                    skip_x_out,
                    swizzle,
                    mn_major_wq_kv,
                )?
            }
        };
        drop(pre_spread);
        let f = self.attn.forward_quantized_local(
            &inp,
            lent,
            move || attn_started.map_or(Ok(()), Started::wait),
            true,
        )?;
        drop(inp);
        let (h_mid, x, x_codes, x_scales, mega_staged, ffn_spread) = if self.attn.reduces() {
            let (h_mid, x, x_codes, x_scales) = streams.all_reduce_write_and_read_norm_quant(
                f,
                h_in,
                &attn_spread,
                &self.ffn_norm,
                false,
                false,
            )?;
            (h_mid, x, x_codes, x_scales, None, None)
        } else {
            let rows = f.into_rows()?;
            let staged = if self.ffn.is_mega_moe() {
                if let Some((mut sym, offsets)) =
                    self.ffn
                        .mega_moe_staging(h_in.len(), h_in.width(), mega_max_tokens)?
                {
                    if let Some((h_mid, x, next_spread)) = streams
                        .write_and_read_norm_mega_mhc_stage_mega(
                            &rows,
                            h_in,
                            &attn_spread,
                            (&self.ffn_connection, &self.ffn_norm),
                            &mut sym,
                            offsets,
                        )?
                    {
                        Some((h_mid, x, sym, offsets, Some(next_spread)))
                    } else {
                        let live = hlse::compute::live_rows()?;
                        let live_opt = live.is_bound().then_some(&live);
                        let res = streams.write_and_read_norm_stage_mega(
                            &rows,
                            h_in,
                            &attn_spread,
                            &self.ffn_norm,
                            &mut sym,
                            live_opt,
                            offsets,
                        )?;
                        drop(live);
                        res.map(|(h_mid, x)| (h_mid, x, sym, offsets, None))
                    }
                } else {
                    None
                }
            } else {
                None
            };
            if let Some((h_mid, x, sym, offsets, next_spread)) = staged {
                (
                    h_mid,
                    x,
                    Tensor::unbound(),
                    Tensor::unbound(),
                    Some((sym, offsets)),
                    next_spread,
                )
            } else if let Some((h_mid, (x, x_codes, x_scales), next_spread)) = streams
                .write_and_read_norm_mega_mhc_quant(
                    &rows,
                    h_in,
                    &attn_spread,
                    (&self.ffn_connection, &self.ffn_norm),
                    false,
                    false,
                )?
            {
                (h_mid, x, x_codes, x_scales, None, Some(next_spread))
            } else {
                let (h_mid, x, x_codes, x_scales) = streams.write_and_read_norm_quant_opts(
                    &rows,
                    h_in,
                    &attn_spread,
                    &self.ffn_norm,
                    false,
                    false,
                )?;
                (h_mid, x, x_codes, x_scales, None, None)
            }
        };
        drop((engram_h, attn_spread));
        Ok(AttnOut {
            h_mid,
            x,
            x_codes,
            x_scales,
            mega_staged,
            ffn_spread,
        })
    }

    fn forward_ffn(
        &self,
        attn: AttnOut,
        tail: BlockTail<'_>,
        streams: &Streams,
        mega_max_tokens: usize,
    ) -> Result<BlockOut> {
        let sm100 = capability_at_least(10, 0).unwrap_or(false);
        let AttnOut {
            h_mid,
            x,
            x_codes,
            x_scales,
            mega_staged,
            ffn_spread: precomputed_ffn_spread,
        } = attn;
        let (mut ffn_spread, precomputed_spread) = match precomputed_ffn_spread {
            Some(spread) => (spread, true),
            None => (streams.spread(&self.ffn_connection, &h_mid)?, false),
        };
        let ffn_started = if precomputed_spread {
            None
        } else {
            streams.start_spread(&self.ffn_connection, &h_mid, &mut ffn_spread)?
        };
        let f = if let Some((mut sym, offsets)) = mega_staged {
            let live = hlse::compute::live_rows()?;
            let topk_staged = self.ffn.try_stage_mega_routes(
                &x,
                &mut sym,
                offsets,
                live.is_bound().then_some(&live),
            )?;
            drop(live);
            let staged_flags =
                MEGA_MOE_STAGED_ACTS | if topk_staged { MEGA_MOE_STAGED_TOPK } else { 0 };
            self.ffn.forward_mega_staged(
                &x,
                None,
                None,
                sym,
                staged_flags,
                offsets.max_tokens,
                move || ffn_started.map_or(Ok(()), Started::wait),
            )?
        } else {
            self.ffn.forward_quantized_local_with_max_tokens(
                &x,
                &x_codes,
                &x_scales,
                mega_max_tokens,
                move || ffn_started.map_or(Ok(()), Started::wait),
            )?
        };
        drop((x, x_codes, x_scales));
        match tail {
            BlockTail::NextNormQuant {
                norm: next_norm,
                connection: next_connection,
                needs_bf16_x,
                wq_kv_uses_deepgemm,
            } => {
                let swizzle = preswizzle_wq_kv(h_mid.len(), h_mid.width(), sm100);
                let skip_x_out = sm100 && !needs_bf16_x;
                let (h_next, nx, nc, ns, next_attn_spread) = if self.ffn.reduces() {
                    let (h_next, nx, nc, ns) = streams.all_reduce_write_and_read_norm_quant(
                        f,
                        &h_mid,
                        &ffn_spread,
                        next_norm,
                        skip_x_out,
                        swizzle,
                    )?;
                    (h_next, nx, nc, ns, None)
                } else {
                    let can_mega_mhc =
                        wq_kv_uses_deepgemm || h_mid.len() <= crate::kernels::BLOCK_LINEAR_MAX_ROWS;
                    let mega_res = if can_mega_mhc {
                        if let crate::hyper::Partial::Rows(ref rows) = f {
                            streams
                                .write_and_read_norm_mega_mhc_quant(
                                    rows,
                                    &h_mid,
                                    &ffn_spread,
                                    (next_connection, next_norm),
                                    skip_x_out,
                                    wq_kv_uses_deepgemm,
                                )?
                                .map(|(h_next, (nx, nc, ns), next_spread)| {
                                    (h_next, nx, nc, ns, Some(next_spread))
                                })
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                    if let Some(done) = mega_res {
                        done
                    } else {
                        let (h_next, nx, nc, ns) = streams.write_partial_and_read_norm_quant_opts(
                            f,
                            &h_mid,
                            &ffn_spread,
                            next_norm,
                            skip_x_out,
                            swizzle,
                        )?;
                        (h_next, nx, nc, ns, None)
                    }
                };
                Ok(BlockOut::Streams(Box::new((
                    h_next,
                    ffn_spread,
                    Some((nx, nc, ns)),
                    next_attn_spread,
                ))))
            }
            BlockTail::FinalNorm(final_norm) => {
                let normalized = streams.all_reduce_write_and_read_norm(
                    f,
                    &h_mid,
                    &ffn_spread,
                    final_norm,
                    self.ffn.reduces(),
                )?;
                Ok(BlockOut::Normalized(normalized))
            }
            BlockTail::PostOnly => {
                let h_next =
                    streams.all_reduce_write(f, &h_mid, &ffn_spread, self.ffn.reduces())?;
                Ok(BlockOut::Streams(Box::new((
                    h_next, ffn_spread, None, None,
                ))))
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn forward(
        &self,
        h: &Tensor,
        pre: (Option<HcMixes>, Option<NormQuant>, Option<HcMixes>),
        engram: EngramInput<'_>,
        tail: BlockTail<'_>,
        streams: &Streams,
        lent: &mut AttentionMetadata<'_>,
        mega_max_tokens: usize,
    ) -> Result<BlockOut> {
        let attn = self.forward_attn(h, pre, engram, streams, lent, mega_max_tokens, false)?;
        self.forward_ffn(attn, tail, streams, mega_max_tokens)
    }
}

/// DeepSeek-V4.1 on one rank, with optional DSpark 3-layer speculative drafter.
pub struct DeepseekV41 {
    embed: Embedding,
    hashing: Option<Hashing>,
    blocks: Vec<Block>,
    norm: RmsNorm,
    head: Head,
    streams: Streams,
    layout: PlaneMap,
    rope: Rope,
    dspark: Option<Dspark>,
    /// Whether the checkpoint carries the DSpark drafter (`Config::has_dspark`): its draft
    /// cache is declared whether or not the drafter is loaded, so a kernel generation that
    /// starts speculating verifies over the layout the epoch laid out.
    carries_drafter: bool,
}

/// Validates that `mesh` only requests parallelism axes implemented by `DeepseekV41`
/// (tensor parallelism and optional expert sharding / expert exchange; no pipeline, sequence,
/// or gather parallelism) and divides attention heads, output groups, and routed experts cleanly.
fn validate_mesh(config: &Config, mesh: &DeviceMesh) -> Result<()> {
    if mesh.pipeline.parts != 1 {
        return Err(Error::new(format!(
            "DeepSeek-V4.1 does not support pipeline parallelism (got {} pipeline stages)",
            mesh.pipeline.parts
        )));
    }
    if mesh.sequence.parts != 1 {
        return Err(Error::new(format!(
            "DeepSeek-V4.1 does not support sequence parallelism (got {} sequence shards)",
            mesh.sequence.parts
        )));
    }
    if mesh.gather.parts != 1 {
        return Err(Error::new(format!(
            "DeepSeek-V4.1 does not support gather parallelism (got {} gather ranks)",
            mesh.gather.parts
        )));
    }
    let tensor_parts = mesh.tensor.parts as usize;
    let expert_parts = mesh.experts.parts as usize;
    if mesh.exchange && expert_parts <= 1 {
        return Err(Error::new(format!(
            "DeepSeek-V4.1 expert exchange requires experts.parts > 1, got {expert_parts}"
        )));
    }
    if !config
        .attention
        .num_attention_heads
        .is_multiple_of(tensor_parts)
    {
        return Err(Error::new(format!(
            "{} attention heads cannot shard evenly across {tensor_parts} tensor ranks",
            config.attention.num_attention_heads
        )));
    }
    if !config.attention.o_groups.is_multiple_of(tensor_parts) {
        return Err(Error::new(format!(
            "{} attention output groups cannot shard evenly across {tensor_parts} tensor ranks",
            config.attention.o_groups
        )));
    }
    if expert_parts > 1 && !config.moe.routed.num_experts.is_multiple_of(expert_parts) {
        return Err(Error::new(format!(
            "{} routed experts cannot shard evenly across {expert_parts} expert ranks",
            config.moe.routed.num_experts
        )));
    }
    Ok(())
}

impl Model for DeepseekV41 {
    type Contexts = DeepseekV41State;

    fn open(checkpoint: &Checkpoint, mesh: &DeviceMesh) -> Result<Self> {
        let config = Config::read(checkpoint)?;
        validate_mesh(&config, mesh)?;
        let weights = checkpoint.weights(DType::Bf16);
        if config.attention.compress_ratios.len() < config.num_hidden_layers {
            return Err(Error::new(format!(
                "{} compression ratios for {} layers",
                config.attention.compress_ratios.len(),
                config.num_hidden_layers
            )));
        }

        let hashing = match config.engram.engram_layer_ids.is_empty() {
            true => None,
            false => Some(Hashing::new(&config.engram, config.vocab_size, checkpoint)?),
        };
        let layout = PlaneMap::new(
            &config.attention,
            config.indexer.index_head_dim,
            config.num_hidden_layers,
            config.positions(),
        )?;
        let rope = Rope::new(&config.rope, config.attention.qk_rope_head_dim)?;
        let eps = config.rms_norm_eps;
        let hidden = config.hidden_size;
        let blocks = (0..config.num_hidden_layers)
            .map(|index| {
                let block = weights.at("layers").at(index);
                let engram = match config
                    .engram
                    .engram_layer_ids
                    .iter()
                    .position(|id| *id == index)
                {
                    Some(order) => Some(Engram::new(&config, block.at("engram"), mesh, order)?),
                    None => None,
                };
                Ok(Block {
                    engram,
                    attn_connection: Connection::new(
                        &block,
                        "hc_attn",
                        config.hyper.hc_mult,
                        hidden,
                    )?,
                    attn_norm: RmsNorm::new(block.at("attn_norm"), hidden, eps)?,
                    attn: Attention::new(&config, block.at("attn"), mesh, index, &layout)?,
                    ffn_connection: Connection::new(
                        &block,
                        "hc_ffn",
                        config.hyper.hc_mult,
                        hidden,
                    )?,
                    ffn_norm: RmsNorm::new(block.at("ffn_norm"), hidden, eps)?,
                    ffn: Experts::new(
                        hidden,
                        &config.moe,
                        block.at("ffn"),
                        mesh,
                        &format!("layers.{index}.ffn"),
                    )?,
                })
            })
            .collect::<Result<Vec<_>>>()?;

        let split = mesh.tensor;
        let ranks = split.parts as usize;
        let head_proj = match ranks {
            1 => BlockScaled::new(
                weights.at("head"),
                hidden,
                config.vocab_size,
                Parallel::None,
            )?,
            _ if config.vocab_size.is_multiple_of(ranks) => BlockScaled::new(
                weights.at("head"),
                hidden,
                config.vocab_size,
                Parallel::Column(split),
            )?,
            _ => {
                return Err(Error::new(format!(
                    "a head of {} rows over {ranks} ranks",
                    config.vocab_size
                )));
            }
        };

        let dspark = match checkpoint.drafts() > 0 && config.dspark.enabled() {
            true => Some(Dspark::open(
                &config,
                &weights,
                mesh,
                layout.plane_width,
                checkpoint.drafts(),
                &checkpoint.acceptance(),
            )?),
            false => None,
        };

        Ok(Self {
            embed: Embedding::new(weights.at("embed"), config.vocab_size, hidden)?,
            hashing,
            blocks,
            norm: RmsNorm::new(weights.at("norm"), hidden, eps)?,
            head: Head::new(head_proj, config.vocab_size, ranks, split.index as usize),
            streams: Streams::new(config.hyper.sinkhorn(hidden, eps)),
            layout,
            rope,
            dspark,
            carries_drafter: config.dspark.enabled(),
        })
    }

    fn contexts(&self) -> DeepseekV41State {
        // A context keeps a position's mark, `MARK` channels of one key and value head, and its
        // row of `plane_width` channels in each of `planes` planes. The planes are the fields of
        // the context's one layer: a page holds every plane of a block, and the programs read
        // them all through one table. Every field is replicated identically across all tensor-
        // parallel ranks (`AxisRange::whole`), so heterogeneous handoffs (such as `TP4` prefill ->
        // `DEP4` `TP1` decode) transfer pages directly without recomputation.
        // DSpark's entries are a function of the target's hidden state at their own positions
        // (no `after`), written only by a forward that drafts: the draft cache.
        DeepseekV41State {
            rows: replicated_planes_context(self.layout.planes, self.layout.plane_width),
            drafter: self
                .carries_drafter
                .then(|| replicated_planes_context(1, self.layout.plane_width).draft()),
        }
    }

    /// The prompt positions no step was issued for, then a verification of the DSpark
    /// drafter's proposals, or a decode without a drafter ([`next_step`]).
    fn next(&self, request: &Request) -> Option<Forward> {
        let drafts = self.dspark.as_ref().map(Dspark::drafts);
        Some(next_step(request, drafts))
    }

    fn forward(&self, batch: &mut Batch<DeepseekV41State>) -> Result<Outputs> {
        let (ids, logits_rows, sampling) = (batch.ids, batch.logits, batch.sampling);
        let (positions, offsets) = (batch.positions, batch.offsets);
        let engram_layers: Vec<(usize, &Engram)> = self
            .blocks
            .iter()
            .enumerate()
            .filter_map(|(id, b)| b.engram.as_ref().map(|e| (id, e)))
            .collect();
        let engram_plan = match &self.hashing {
            Some(hashing) => EngramPlan::try_new(&engram_layers, hashing, ids, positions, offsets)?,
            None => None,
        };

        // The inputs of the drafter's target layers, each in its capture slot, and `main_proj`'s
        // MXFP8 input, whose slice of each capture is quantized as soon as it is captured.
        let held: Vec<OnceCell<Tensor>> = (0..self
            .dspark
            .as_ref()
            .map_or(0, |dspark| dspark.target_layers.len()))
            .map(|_| OnceCell::new())
            .collect();
        let mut main_input = match &self.dspark {
            Some(dspark) => dspark.main_input(ids.len())?,
            None => None,
        };
        let mut captured = Captures::new(&held, main_input.as_mut());

        let engram_exchanges = engram_layers.iter().any(|&(_, e)| e.exchanges());
        let carry = if let (Some(plan), Some(hashing)) = (engram_plan, &self.hashing) {
            self.forward_engram_planned(plan, &engram_layers, hashing, batch, &mut captured)?
        } else if let (true, Some(hashing)) = (engram_exchanges, &self.hashing) {
            self.forward_engram_exchanged(&engram_layers, hashing, batch, &mut captured)?
        } else {
            self.forward_plain(batch, &mut captured)?
        };
        let normalized = carry.finish(&self.streams, &self.norm)?;

        let is_verify = batch.function() == VERIFY;
        let reads_logits = is_verify && self.dspark.as_ref().is_some_and(Dspark::reads);
        let (chosen, target_logits) = if !reads_logits && greedy(sampling) {
            (self.head.greedy_argmax(&normalized, logits_rows)?, None)
        } else {
            let logits = self.head.forward(&normalized, logits_rows)?;
            let tokens = sample(&logits, sampling)?;
            (tokens, Some(logits))
        };

        let Some(dspark) = &self.dspark else {
            return Ok(Outputs::tokens(chosen).hidden(normalized));
        };
        captured.finish()?;
        let main_x = dspark.combine_hidden(&held, main_input.as_ref())?;
        drop((held, main_input));
        self.finish_dspark(dspark, batch, (chosen, target_logits), normalized, main_x)
    }

    fn compute_logits(&self, hidden: &Tensor) -> Result<Tensor> {
        self.head.project(hidden)
    }
}

impl DeepseekV41 {
    /// Runs the overlapped Engram backbone schedule: forks hashes/lookups beside early layers,
    /// overlaps WKV publishes across `ENGRAM_LATE_LEAD` layers, and executes trailing blocks.
    fn forward_engram_planned(
        &self,
        mut plan: EngramPlan,
        engram_layers: &[(usize, &Engram)],
        hashing: &Hashing,
        batch: &mut Batch<DeepseekV41State>,
        captured: &mut Captures<'_>,
    ) -> Result<StreamCarry> {
        let (ids, positions, offsets) = (batch.ids, batch.positions, batch.offsets);
        let reduce_at = plan.reduce_at();
        let first_engram_id = engram_layers[0].0;
        let uses_side = plan.uses_side_stream();

        let lookup_started =
            plan.start_hash_lookup(engram_layers, hashing, ids, positions, offsets)?;
        let is_prefill = is_prefill_step(
            batch.function(),
            self.dspark.is_some(),
            offsets.len().saturating_sub(1),
            ids.len(),
        );
        let (streams, mut lent) = self.begin(
            ids,
            positions,
            offsets,
            is_prefill,
            &mut batch.contexts.rows,
        )?;
        let mut carry = StreamCarry::new(streams);

        // Phase 0: started hash + lookup runs beside layers `0..reduce_at` and `reduce_at` Attn.
        let reduce_attn = {
            for layer_id in 0..reduce_at {
                self.run_block(layer_id, EngramInput::None, &mut carry, captured, &mut lent)?;
            }
            let cur_h = carry.take_h()?;
            let attn = self.blocks[reduce_at].forward_attn(
                &cur_h,
                (
                    carry.pre.take(),
                    carry.pre_input.take(),
                    carry.pre_attn_spread.take(),
                ),
                EngramInput::None,
                &self.streams,
                &mut lent,
                carry.mega_max_tokens,
                false,
            )?;
            self.maybe_capture(reduce_at, cur_h, captured)?;
            lookup_started.wait()?;
            attn
        };
        plan.reduce_lookups()?;

        // Phase 1: overlap the first Engram layer's WKV quarter + publish with `reduce_at`'s FFN.
        {
            let first_started = uses_side
                .then(|| plan.start_wkv_publish(0, engram_layers[0].1))
                .transpose()?;
            let tail = self.block_tail(reduce_at, reduce_attn.h_mid.len())?;
            let out = self.blocks[reduce_at].forward_ffn(
                reduce_attn,
                tail,
                &self.streams,
                carry.mega_max_tokens,
            )?;
            carry.apply(out);
            if let Some(started) = first_started {
                started.wait()?;
            }
        }

        // Phase 2: consume each Engram layer, overlapping late publishes `ENGRAM_LATE_LEAD` ahead.
        let mut next_layer = reduce_at + 1;
        for (order, &(target_id, engram)) in engram_layers.iter().enumerate() {
            if order > 0 {
                let lead_start = target_id.saturating_sub(ENGRAM_LATE_LEAD).max(next_layer);
                for layer_id in next_layer..lead_start {
                    self.run_block(layer_id, EngramInput::None, &mut carry, captured, &mut lent)?;
                }
                if uses_side && lead_start < target_id {
                    let late_started = plan.start_wkv_publish(order, engram)?;
                    for layer_id in lead_start..target_id {
                        self.run_block(
                            layer_id,
                            EngramInput::None,
                            &mut carry,
                            captured,
                            &mut lent,
                        )?;
                    }
                    late_started.wait()?;
                } else {
                    for layer_id in lead_start..target_id {
                        self.run_block(
                            layer_id,
                            EngramInput::None,
                            &mut carry,
                            captured,
                            &mut lent,
                        )?;
                    }
                }
            } else {
                debug_assert_eq!(next_layer, first_engram_id);
            }

            plan.publish_inline(order, engram)?;
            let engram_out = plan.collect_gate(order, carry.h_ref()?, engram)?;
            self.run_block(
                target_id,
                EngramInput::Ready(engram_out),
                &mut carry,
                captured,
                &mut lent,
            )?;
            next_layer = target_id + 1;
        }

        // Phase 3: remaining backbone layers after the last Engram layer.
        drop(plan);
        for layer_id in next_layer..self.blocks.len() {
            self.run_block(layer_id, EngramInput::None, &mut carry, captured, &mut lent)?;
        }
        Ok(carry)
    }

    /// Runs the `DEP` backbone schedule where Engram tables are sharded across `Axis::Experts`:
    ///
    /// On Blackwell SM100 with `Axis::Experts` symmetric memory, each Engram layer `target_id >= 1`
    /// runs its own single-layer NVSwitch symmetric lookup on the forward's branch stream
    /// (`collective::start(Axis::Experts, ...)`) concurrently with layer `target_id - 1`'s
    /// attention block (`begin + L0 attn` for Layer 1, `L13 attn` for Layer 14), joining strictly
    /// before `target_id - 1`'s `MegaMoE` so no cross-rank collective deadlock can occur.
    /// Non-Blackwell and `Target::Meta` deployments fall back to `exchange_engram_lookups`.
    fn forward_engram_exchanged(
        &self,
        engram_layers: &[(usize, &Engram)],
        hashing: &Hashing,
        batch: &mut Batch<DeepseekV41State>,
        captured: &mut Captures<'_>,
    ) -> Result<StreamCarry> {
        let (ids, positions, offsets) = (batch.ids, batch.positions, batch.offsets);
        let tokens = ids.len();
        let is_prefill = is_prefill_step(
            batch.function(),
            self.dspark.is_some(),
            offsets.len().saturating_sub(1),
            tokens,
        );
        let hashes = hashing.hash(ids, positions, offsets)?;
        let hash_shape = hashes.shape();
        let cols = hash_shape[2];
        let dim = engram_layers[0].1.head_dim();
        let all_fp8_uniform = engram_layers
            .iter()
            .all(|&(_, e)| e.is_fp8_e8m0() && e.head_dim() == dim);

        if tokens > 0
            && all_fp8_uniform
            && hashes.dtype() == DType::I32
            && let Some(step_capacity) = hlse::compute::expert_capacity()?
            && let Some(mut sym) = engram_sym_exchange_buffer(engram_layers.len(), cols, dim)?
        {
            let live = hlse::compute::live_rows()?;
            let live_opt = live.is_bound().then_some(&live);
            let mega_max_tokens = mega_moe_step_max_tokens(step_capacity);
            let mut pending_lookup: Option<(usize, Tensor)> = None;

            // If Layer 1 is an Engram layer (`engram_layers[0].0 == 1`), start its single-layer
            // symmetric exchange BEFORE `self.begin(...)` so it overlaps both `begin` (`embed` +
            // `kv_write`) and Layer 0 attention on the branch stream, then join before Layer 0
            // `MegaMoE`.
            let (mut carry, mut lent, start_layer) = if let Some(&(1, engram0)) =
                engram_layers.first()
            {
                let mut layer0_out = Tensor::temporary(&[tokens, cols * dim], DType::Bf16);
                let src0 = [engram0.lookup_source()];
                let started0 = start_engram_sym_exchange(
                    &hashes,
                    live_opt,
                    &src0,
                    0,
                    &mut sym,
                    &mut layer0_out,
                )?;
                let (streams, mut lent) = self.begin(
                    ids,
                    positions,
                    offsets,
                    is_prefill,
                    &mut batch.contexts.rows,
                )?;
                let mut carry = StreamCarry::new(streams);
                carry.mega_max_tokens = mega_max_tokens;
                let cur_h = carry.take_h()?;
                let attn = self.blocks[0].forward_attn(
                    &cur_h,
                    (
                        carry.pre.take(),
                        carry.pre_input.take(),
                        carry.pre_attn_spread.take(),
                    ),
                    EngramInput::None,
                    &self.streams,
                    &mut lent,
                    carry.mega_max_tokens,
                    true,
                )?;
                self.maybe_capture(0, cur_h, captured)?;
                started0.map_or(Ok(()), Started::wait)?;
                pending_lookup = Some((1, layer0_out));
                let tail = self.block_tail(0, attn.h_mid.len())?;
                let out =
                    self.blocks[0].forward_ffn(attn, tail, &self.streams, carry.mega_max_tokens)?;
                carry.apply(out);
                (carry, lent, 1usize)
            } else {
                let (streams, lent) = self.begin(
                    ids,
                    positions,
                    offsets,
                    is_prefill,
                    &mut batch.contexts.rows,
                )?;
                let mut carry = StreamCarry::new(streams);
                carry.mega_max_tokens = mega_max_tokens;
                (carry, lent, 0usize)
            };

            for layer_id in start_layer..self.blocks.len() {
                let consumed = match pending_lookup.take() {
                    Some((tid, rows)) if tid == layer_id => Some(rows),
                    other => {
                        pending_lookup = other;
                        // Handle synthetic `target_id == 0` synchronously when no preceding layer
                        // existed to overlap with.
                        if let Some((order, &(_, engram))) = engram_layers
                            .iter()
                            .enumerate()
                            .find(|&(_, &(tid, _))| tid == layer_id)
                        {
                            let mut rows = Tensor::temporary(&[tokens, cols * dim], DType::Bf16);
                            launch_engram_sym_exchange(
                                &hashes,
                                live_opt,
                                &[engram.lookup_source()],
                                order,
                                &mut sym,
                                &mut rows,
                            )?;
                            Some(rows)
                        } else {
                            None
                        }
                    }
                };
                let engram_in = consumed
                    .as_ref()
                    .map_or(EngramInput::None, EngramInput::Lookup);

                if let Some((next_order, &(next_tid, next_engram))) = engram_layers
                    .iter()
                    .enumerate()
                    .find(|&(_, &(tid, _))| tid == layer_id + 1)
                {
                    let mut next_out = Tensor::temporary(&[tokens, cols * dim], DType::Bf16);
                    let src = [next_engram.lookup_source()];
                    let started = start_engram_sym_exchange(
                        &hashes,
                        live_opt,
                        &src,
                        next_order,
                        &mut sym,
                        &mut next_out,
                    )?;
                    let cur_h = carry.take_h()?;
                    let attn = self.blocks[layer_id].forward_attn(
                        &cur_h,
                        (
                            carry.pre.take(),
                            carry.pre_input.take(),
                            carry.pre_attn_spread.take(),
                        ),
                        engram_in,
                        &self.streams,
                        &mut lent,
                        carry.mega_max_tokens,
                        true,
                    )?;
                    self.maybe_capture(layer_id, cur_h, captured)?;
                    started.map_or(Ok(()), Started::wait)?;
                    drop(consumed);
                    pending_lookup = Some((next_tid, next_out));
                    let tail = self.block_tail(layer_id, attn.h_mid.len())?;
                    let out = self.blocks[layer_id].forward_ffn(
                        attn,
                        tail,
                        &self.streams,
                        carry.mega_max_tokens,
                    )?;
                    carry.apply(out);
                } else {
                    self.run_block(layer_id, engram_in, &mut carry, captured, &mut lent)?;
                    drop(consumed);
                }
            }
            drop((pending_lookup, live, sym, hashes));
            return Ok(carry);
        }

        let (streams, mut lent) = self.begin(
            ids,
            positions,
            offsets,
            is_prefill,
            &mut batch.contexts.rows,
        )?;
        let mut carry = StreamCarry::new(streams);

        let (lookup_all, step_capacity) = exchange_engram_lookups(engram_layers, &hashes)?;
        carry.mega_max_tokens = mega_moe_step_max_tokens(step_capacity);
        drop(hashes);

        let mut next_order = 0usize;
        for layer_id in 0..self.blocks.len() {
            if let Some(&(target_id, _)) = engram_layers.get(next_order)
                && target_id == layer_id
            {
                let rows = lookup_all.narrow(0, next_order * tokens, tokens)?;
                self.run_block(
                    layer_id,
                    EngramInput::Lookup(&rows),
                    &mut carry,
                    captured,
                    &mut lent,
                )?;
                next_order += 1;
            } else {
                self.run_block(layer_id, EngramInput::None, &mut carry, captured, &mut lent)?;
            }
        }
        drop(lookup_all);
        Ok(carry)
    }

    /// Runs the non-overlapped backbone schedule (inline Engram hashing when configured).
    fn forward_plain(
        &self,
        batch: &mut Batch<DeepseekV41State>,
        captured: &mut Captures<'_>,
    ) -> Result<StreamCarry> {
        let (ids, positions, offsets) = (batch.ids, batch.positions, batch.offsets);
        let is_prefill = is_prefill_step(
            batch.function(),
            self.dspark.is_some(),
            offsets.len().saturating_sub(1),
            ids.len(),
        );
        let (streams, mut lent) = self.begin(
            ids,
            positions,
            offsets,
            is_prefill,
            &mut batch.contexts.rows,
        )?;
        let mut carry = StreamCarry::new(streams);
        let hashes = self
            .hashing
            .as_ref()
            .map(|hashing| hashing.hash(ids, positions, offsets))
            .transpose()?;
        for layer_id in 0..self.blocks.len() {
            let engram_in = hashes
                .as_ref()
                .map_or(EngramInput::None, EngramInput::Hashes);
            self.run_block(layer_id, engram_in, &mut carry, captured, &mut lent)?;
        }
        Ok(carry)
    }

    /// Runs optional speculative verification acceptance and DSpark proposal generation.
    fn finish_dspark(
        &self,
        dspark: &Dspark,
        batch: &mut Batch<DeepseekV41State>,
        (chosen, mut target_logits): (Tensor, Option<Tensor>),
        normalized: Tensor,
        main_x: Tensor,
    ) -> Result<Outputs> {
        let (ids, positions, offsets) = (batch.ids, batch.positions, batch.offsets);
        let is_verify = batch.function() == VERIFY;
        let parents = batch.parents;
        let draws = batch.draws;
        let propose_step = ProposeStep {
            ids,
            positions,
            offsets,
            logits: batch.logits,
            following: batch.following,
            sampling: batch.sampling,
            draws,
        };
        let drafter_ctx =
            batch.contexts.drafter.as_mut().ok_or_else(|| {
                Error::new("DSpark drafter enabled without lent `drafter` context")
            })?;

        if is_verify {
            let tokens = ids.len();
            let unbound = Tensor::unbound();
            let reads = dspark.reads();
            let keeps = dspark.keeps();
            if reads {
                let target = target_logits.as_mut().ok_or_else(|| {
                    Error::new("verification reads target distributions without target logits")
                })?;
                distribution(target)?;
            }
            let mut commit = Tensor::temporary(&[tokens], DType::U32);
            let mut committed = Tensor::temporary(&[tokens], DType::U32);
            call::<Accept>(AcceptArgs {
                chosen: if reads { &unbound } else { &chosen },
                ids,
                parents,
                offsets,
                rule: dspark.rule(),
                rates: dspark.rates(),
                draws,
                target: if reads {
                    target_logits.as_ref().unwrap_or(&unbound)
                } else {
                    &unbound
                },
                draft: if keeps { batch.draft } else { &unbound },
                draft_rows: if keeps { batch.draft_rows } else { &unbound },
                commit: &mut commit,
                committed: &mut committed,
            })?;
            drop((chosen, target_logits));

            let proposal = dspark.propose(
                &propose_step,
                (&committed, Some(&commit)),
                &main_x,
                drafter_ctx,
                (&self.embed, &self.head),
                (&self.streams, &self.rope),
            )?;
            drop(main_x);
            return Ok(Outputs::tokens(committed)
                .commit(commit)
                .propose(proposal)
                .hidden(normalized));
        }

        drop(target_logits);
        let proposal = dspark.propose(
            &propose_step,
            (&chosen, None),
            &main_x,
            drafter_ctx,
            (&self.embed, &self.head),
            (&self.streams, &self.rope),
        )?;
        drop(main_x);
        Ok(Outputs::tokens(chosen).propose(proposal).hidden(normalized))
    }

    /// The step's first work on the main stream: the hyper-connection streams of `ids`, each a
    /// copy of the token's embedding, and the embedding's keys placed in the target context
    /// (`rows`) from the first stream, with the step's lent placement.
    fn begin<'s>(
        &'s self,
        ids: &Tensor,
        positions: &'s Tensor,
        offsets: &'s Tensor,
        is_prefill: bool,
        rows: &mut Context,
    ) -> Result<(Tensor, AttentionMetadata<'s>)> {
        let streams = self.streams.embed(&self.embed, ids)?;
        let (tables, slots, planes) = self.place(&streams, rows)?;

        let lent = AttentionMetadata {
            positions,
            offsets,
            tables,
            slots,
            planes: RefCell::new(planes),
            rope: &self.rope,
            is_prefill,
            selection: None,
            candidates: None,
            dedup: None,
        };
        Ok((streams, lent))
    }

    fn block_tail(&self, layer_id: usize, tokens: usize) -> Result<BlockTail<'_>> {
        let last_layer = self.blocks.len().saturating_sub(1);
        if layer_id == last_layer {
            Ok(BlockTail::FinalNorm(&self.norm))
        } else if let Some(next_block) = self.blocks.get(layer_id + 1)
            && next_block.engram.is_none()
        {
            Ok(BlockTail::NextNormQuant {
                norm: &next_block.attn_norm,
                connection: &next_block.attn_connection,
                needs_bf16_x: next_block.attn.needs_bf16_x(),
                wq_kv_uses_deepgemm: next_block.attn.wq_kv_uses_deepgemm(tokens)?,
            })
        } else {
            Ok(BlockTail::PostOnly)
        }
    }

    fn maybe_capture(
        &self,
        layer_id: usize,
        cur_h: Tensor,
        captured: &mut Captures<'_>,
    ) -> Result<()> {
        if let Some(dspark) = &self.dspark
            && let Some(slot) = dspark.target_layers.slot(layer_id)
        {
            captured.capture(slot, cur_h)?;
        }
        Ok(())
    }

    fn run_block(
        &self,
        layer_id: usize,
        engram: EngramInput<'_>,
        carry: &mut StreamCarry,
        captured: &mut Captures<'_>,
        lent: &mut AttentionMetadata<'_>,
    ) -> Result<()> {
        let cur_h = carry.take_h()?;
        let tail = self.block_tail(layer_id, cur_h.len())?;
        let out = self.blocks[layer_id].forward(
            &cur_h,
            (
                carry.pre.take(),
                carry.pre_input.take(),
                carry.pre_attn_spread.take(),
            ),
            engram,
            tail,
            &self.streams,
            lent,
            carry.mega_max_tokens,
        )?;
        self.maybe_capture(layer_id, cur_h, captured)?;
        carry.apply(out);
        Ok(())
    }

    /// Binds all 16 planes of the target context (`rows`), the fields of its one layer, returning
    /// `(tables, slots, planes)`: the layer's table and slots serve every plane. The written mark
    /// is the first `MARK` features of each token's embedding, read from the first of the streams
    /// `h` `[tokens, hc, hidden]`, every stream being a copy of the embedding.
    fn place(&self, h: &Tensor, rows: &mut Context) -> Result<(Tensor, Tensor, Vec<Tensor>)> {
        let shape = h.shape();
        let tokens = shape[0];
        // Rows of `[tokens, hc · hidden]` begin with stream 0, so their first `MARK` columns are
        // the embedding's.
        let key = h
            .reshape(&[tokens, shape[1] * shape[2]])?
            .narrow(1, 0, MARK)?
            .contiguous()?
            .reshape(&[tokens, 1, MARK])?;

        // The context's one layer: its mark raises the written flag of every page the step's
        // tokens write, and each plane is a field of those pages.
        let (past, present) = rows.split();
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

        let (_, present) = rows.split();
        let mut planes = Vec::with_capacity(self.layout.planes);
        let mut tables = Tensor::unbound();
        let mut slots = Tensor::unbound();
        for (plane, name) in PLANE_FIELDS[..self.layout.planes].iter().enumerate() {
            let lent = hlse::context::pages(present, 0, name)?;
            if plane == 0 {
                tables = lent.tables;
                slots = lent.slots;
            }
            planes.push(lent.blocks);
        }

        Ok((tables, slots, planes))
    }
}

/// Builds a single-layer DeepSeek-V4.1 compact MLA KV/index context with `planes` planes of
/// `plane_width` BF16 elements, declaring every field replicated (`AxisRange::whole`) across
/// tensor-parallel ranks so cross-topology KV handoffs (e.g. `TP4` <-> `DEP4`) copy pages
/// directly from any lender rank without recomputation.
fn replicated_planes_context(planes: usize, plane_width: usize) -> Context {
    let width = [plane_width];
    let mut fields = vec![
        (KEYS, DType::Bf16, &[1, MARK][..]),
        (VALUES, DType::Bf16, &[1, MARK][..]),
    ];
    fields.extend(
        PLANE_FIELDS[..planes]
            .iter()
            .map(|name| (*name, DType::Bf16, &width[..])),
    );
    let mut ctx = Context::append(1, &fields)
        .encoded()
        .shard(KEYS, 0, &[AxisRange::whole(1)])
        .shard(VALUES, 0, &[AxisRange::whole(1)]);
    for name in &PLANE_FIELDS[..planes] {
        ctx = ctx.shard(name, 0, &[AxisRange::whole(plane_width)]);
    }
    ctx
}

/// Whether a step is prefill (where padded CUDA graph buckets carry `requests = max_decode_rows`
/// with up to `requests - 1` empty rows) rather than a uniform-stride decode/verify batch.
///
/// `DeepseekV41::next` delegates to `layers::step::next_step`:
/// - Speculative decode always runs `VERIFY` (`"verify"`), with uniform stride `1 + drafts`.
/// - When DSpark is enabled (`has_dspark`), every non-`VERIFY` step (`"forward"`) is prefill.
/// - Without DSpark, 1-token decode runs `"forward"` with `tokens == requests`, while every
///   multi-token `"forward"` step (`tokens > requests`) is prefill.
fn is_prefill_step(function: &str, has_dspark: bool, requests: usize, tokens: usize) -> bool {
    function != VERIFY && (has_dspark || tokens > requests)
}

#[cfg(test)]
mod tests {
    use super::*;
    use hlse::mesh::Projection;

    fn test_config() -> Config {
        Config::parse(include_bytes!("../tests/fixtures/config.json")).unwrap()
    }

    fn mesh(
        tensor: Split,
        pipeline: Split,
        sequence: Split,
        gather: Split,
        experts: Split,
        exchange: bool,
    ) -> DeviceMesh {
        DeviceMesh {
            tensor,
            pipeline,
            sequence,
            gather,
            experts,
            projection: Projection::Gather,
            exchange,
        }
    }

    #[test]
    fn validate_mesh_accepts_tp_tep_dep_and_rejects_unsupported_axes() -> Result<()> {
        let cfg = test_config();
        // Valid: TP1, TP4, TEP4, DEP4.
        validate_mesh(
            &cfg,
            &mesh(
                Split::WHOLE,
                Split::WHOLE,
                Split::WHOLE,
                Split::WHOLE,
                Split::WHOLE,
                false,
            ),
        )?;
        validate_mesh(
            &cfg,
            &mesh(
                Split::new(4, 0)?,
                Split::WHOLE,
                Split::WHOLE,
                Split::WHOLE,
                Split::WHOLE,
                false,
            ),
        )?;
        validate_mesh(
            &cfg,
            &mesh(
                Split::new(4, 1)?,
                Split::WHOLE,
                Split::WHOLE,
                Split::WHOLE,
                Split::new(4, 1)?,
                false,
            ),
        )?;
        validate_mesh(
            &cfg,
            &mesh(
                Split::WHOLE,
                Split::WHOLE,
                Split::WHOLE,
                Split::WHOLE,
                Split::new(4, 2)?,
                true,
            ),
        )?;

        // Invalid: pipeline, sequence, gather, exchange with 1 expert, non-divisible experts/heads.
        assert!(
            validate_mesh(
                &cfg,
                &mesh(
                    Split::WHOLE,
                    Split::new(2, 0)?,
                    Split::WHOLE,
                    Split::WHOLE,
                    Split::WHOLE,
                    false
                )
            )
            .is_err()
        );
        assert!(
            validate_mesh(
                &cfg,
                &mesh(
                    Split::WHOLE,
                    Split::WHOLE,
                    Split::new(2, 0)?,
                    Split::WHOLE,
                    Split::WHOLE,
                    false
                )
            )
            .is_err()
        );
        assert!(
            validate_mesh(
                &cfg,
                &mesh(
                    Split::WHOLE,
                    Split::WHOLE,
                    Split::WHOLE,
                    Split::new(2, 0)?,
                    Split::WHOLE,
                    false
                )
            )
            .is_err()
        );
        assert!(
            validate_mesh(
                &cfg,
                &mesh(
                    Split::WHOLE,
                    Split::WHOLE,
                    Split::WHOLE,
                    Split::WHOLE,
                    Split::WHOLE,
                    true
                )
            )
            .is_err()
        );
        assert!(
            validate_mesh(
                &cfg,
                &mesh(
                    Split::WHOLE,
                    Split::WHOLE,
                    Split::WHOLE,
                    Split::WHOLE,
                    Split::new(5, 0)?,
                    true
                )
            )
            .is_err()
        );
        assert!(
            validate_mesh(
                &cfg,
                &mesh(
                    Split::new(3, 0)?,
                    Split::WHOLE,
                    Split::WHOLE,
                    Split::WHOLE,
                    Split::WHOLE,
                    false
                )
            )
            .is_err()
        );
        Ok(())
    }

    #[test]
    fn replicated_planes_context_declares_whole_axis_shards_for_cross_tp_handoff() {
        let cfg = test_config();
        let layout = PlaneMap::new(
            &cfg.attention,
            cfg.indexer.index_head_dim,
            cfg.num_hidden_layers,
            cfg.positions(),
        )
        .expect("layout");
        let rows = replicated_planes_context(layout.planes, layout.plane_width);
        let drafter = replicated_planes_context(1, layout.plane_width).draft();
        // Verify exact byte layout is unchanged while every field is explicitly sharded as
        // `AxisRange::whole` (no panics on bounds/extent checks).
        assert_eq!(rows.layers(), 1);
        assert_eq!(drafter.layers(), 1);
    }

    #[test]
    fn is_prefill_step_distinguishes_prefill_from_decode_and_verify() {
        use layers::step::FORWARD;

        // DSpark enabled: every non-VERIFY (`"forward"`) step is prefill, including padded graph
        // buckets where `requests == 128` (`tokens == 128/512/2048/4096`).
        assert!(is_prefill_step(FORWARD, true, 128, 4096));
        assert!(is_prefill_step(FORWARD, true, 128, 2048));
        assert!(is_prefill_step(FORWARD, true, 128, 512));
        assert!(is_prefill_step(FORWARD, true, 128, 128));
        assert!(is_prefill_step(FORWARD, true, 1, 4096));

        // DSpark speculative verify (`"verify"`): uniform-stride decode, never prefill.
        assert!(!is_prefill_step(VERIFY, true, 16, 96));
        assert!(!is_prefill_step(VERIFY, true, 32, 192));
        assert!(!is_prefill_step(VERIFY, true, 48, 288));

        // Without DSpark: `"forward"` with `tokens > requests` is prefill; `tokens == requests`
        // is 1-token decode.
        assert!(is_prefill_step(FORWARD, false, 128, 4096));
        assert!(is_prefill_step(FORWARD, false, 128, 512));
        assert!(is_prefill_step(FORWARD, false, 1, 4096));
        assert!(!is_prefill_step(FORWARD, false, 64, 64));
        assert!(!is_prefill_step(FORWARD, false, 128, 128));
    }
}

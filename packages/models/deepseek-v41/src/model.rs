//! The model: open, declare, next, forward (target backbone + optional DSpark speculative drafter).

use std::cell::{OnceCell, RefCell};

use evoserve::compute::Started;
use layers::nn::{Embedding, HyperStreams, RmsNorm, SinkhornConfig, sample};
use layers::ops::{Accept, AcceptArgs, KEYS, KvWrite, KvWriteArgs, VALUES};
use layers::prelude::*;
use layers::step::{VERIFY, greedy, next_step};

use crate::attention::{Attention, Layout, Lent, MARK, PLANE_FIELDS, PLANES, Rope};
use crate::config::Config;
use crate::dspark::{Captures, Dspark, TARGET_LAYERS};
use crate::engram::{Engram, EngramPlan, Hashing};
use crate::hyper::{Connection, NormQuant, Partial, Spread, Streams};
use crate::kernels::ENGRAM_LATE_LEAD;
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

struct Step<'a> {
    lent: Lent<'a>,
    rope: &'a Rope,
    selection: Option<Tensor>,
    candidates: Option<Tensor>,
    dedup: Option<(usize, usize, Tensor, Tensor)>,
}

/// Output of [`Block::forward_attn`] handed to [`Block::forward_ffn`]: the post-attention residual
/// streams and the normalized/quantized FFN input.
struct AttnOut {
    h_mid: Tensor,
    x: Tensor,
    x_codes: Tensor,
    x_scales: Tensor,
}

/// Optional Engram input for a block: already collected from the symmetric mailbox, raw n-gram
/// hashes for the inline fallback path, or none on non-Engram blocks.
enum EngramInput<'a> {
    None,
    Ready(Tensor),
    Hashes(&'a Tensor),
}

enum BlockTail<'a> {
    NextNormQuant {
        norm: &'a RmsNorm,
        needs_bf16_x: bool,
    },
    FinalNorm(&'a RmsNorm),
    PostOnly,
}

/// What a block hands the next: the streams, their spread and the next block's normalized
/// input when it computed it (boxed: three tensors and a spread against the final norm's one), or
/// the final normalized rows.
enum BlockOut {
    Streams(Box<(Tensor, Spread, Option<NormQuant>)>),
    Normalized(Tensor),
}

/// Whether single-group `wq_kv` (`[tokens, hidden]` BF16) dispatches to cuBLASLt `Mxfp8Gemm` on
/// `sm_100+` (`tokens > 16`) and can consume 1D `128x4` pre-swizzled `VEC32_UE8M0` scales directly
/// without a standalone `swizzle_a_scale` launch.
fn preswizzle_wq_kv(tokens: usize, width: usize, sm100: bool) -> bool {
    sm100 && tokens > 16 && width.is_multiple_of(32)
}

impl Block {
    fn forward_attn(
        &self,
        h: &Tensor,
        pre: Option<Spread>,
        pre_input: Option<NormQuant>,
        engram: EngramInput<'_>,
        streams: &Streams,
        step: &mut Step<'_>,
    ) -> Result<AttnOut> {
        let sm100 = compute::properties().is_ok_and(|p| p.capability >= (10, 0));
        let engram_h = match (engram, &self.engram) {
            (EngramInput::Ready(out), _) => Some(out),
            (EngramInput::Hashes(hashes), Some(engram)) => Some(engram.forward(h, hashes)?),
            _ => None,
        };
        let h_in = engram_h.as_ref().unwrap_or(h);

        let mut attn_spread = streams.spread(&self.attn_connection, h_in)?;
        let attn_started = streams.start_spread(&self.attn_connection, h_in, &mut attn_spread)?;
        let (x, x_codes, x_scales) = match (engram_h.is_none(), pre_input) {
            (true, Some(inp)) => inp,
            _ => {
                let swizzle = preswizzle_wq_kv(h_in.len(), h_in.width(), sm100);
                let skip_x_out = sm100 && !self.attn.needs_bf16_x();
                streams.read_norm_quant_opts(
                    h_in,
                    pre.as_ref(),
                    &self.attn_norm,
                    skip_x_out,
                    swizzle,
                )?
            }
        };
        drop(pre);
        let (f, published) = self.attn.forward_quantized_local(
            &x,
            &x_codes,
            &x_scales,
            &step.lent,
            step.rope,
            &mut step.selection,
            &mut step.candidates,
            &mut step.dedup,
            move || attn_started.map_or(Ok(()), Started::wait),
            true,
        )?;
        drop((x, x_codes, x_scales));
        let (h_mid, x, x_codes, x_scales) = streams.all_reduce_write_and_read_norm_quant(
            Partial::Rows(f),
            h_in,
            &attn_spread,
            &self.ffn_norm,
            self.attn.reduces(),
            false,
            false,
            published,
        )?;
        drop((engram_h, attn_spread));
        Ok(AttnOut {
            h_mid,
            x,
            x_codes,
            x_scales,
        })
    }

    fn forward_ffn(
        &self,
        attn: AttnOut,
        tail: BlockTail<'_>,
        streams: &Streams,
    ) -> Result<BlockOut> {
        let sm100 = compute::properties().is_ok_and(|p| p.capability >= (10, 0));
        let AttnOut {
            h_mid,
            x,
            x_codes,
            x_scales,
        } = attn;
        let mut ffn_spread = streams.spread(&self.ffn_connection, &h_mid)?;
        let ffn_started = streams.start_spread(&self.ffn_connection, &h_mid, &mut ffn_spread)?;
        let f = self
            .ffn
            .forward_quantized_local(&x, &x_codes, &x_scales, move || {
                ffn_started.map_or(Ok(()), Started::wait)
            })?;
        drop((x, x_codes, x_scales));
        match tail {
            BlockTail::NextNormQuant {
                norm: next_norm,
                needs_bf16_x,
            } => {
                let swizzle = preswizzle_wq_kv(h_mid.len(), h_mid.width(), sm100);
                let skip_x_out = sm100 && !needs_bf16_x;
                let (h_next, nx, nc, ns) = streams.all_reduce_write_and_read_norm_quant(
                    f,
                    &h_mid,
                    &ffn_spread,
                    next_norm,
                    self.ffn.reduces(),
                    skip_x_out,
                    swizzle,
                    false,
                )?;
                Ok(BlockOut::Streams(Box::new((
                    h_next,
                    ffn_spread,
                    Some((nx, nc, ns)),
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
                Ok(BlockOut::Streams(Box::new((h_next, ffn_spread, None))))
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn forward(
        &self,
        h: &Tensor,
        pre: Option<Spread>,
        pre_input: Option<NormQuant>,
        engram: EngramInput<'_>,
        tail: BlockTail<'_>,
        streams: &Streams,
        step: &mut Step<'_>,
    ) -> Result<BlockOut> {
        let attn = self.forward_attn(h, pre, pre_input, engram, streams, step)?;
        self.forward_ffn(attn, tail, streams)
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
    layout: Layout,
    rope: Rope,
    dspark: Option<Dspark>,
    /// Whether the checkpoint carries the DSpark drafter (`Config::has_dspark`): its draft
    /// cache is declared whether or not the drafter is loaded, so a kernel generation that
    /// starts speculating verifies over the layout the epoch laid out.
    carries_drafter: bool,
}

impl Model for DeepseekV41 {
    type Contexts = DeepseekV41State;

    fn open(checkpoint: &Checkpoint, mesh: &DeviceMesh) -> Result<Self> {
        let config: Config = checkpoint.config()?;
        let weights = checkpoint.weights(DType::Bf16);
        if config.compress_ratios.len() < config.num_hidden_layers {
            return Err(Error::new(format!(
                "{} compression ratios for {} layers",
                config.compress_ratios.len(),
                config.num_hidden_layers
            )));
        }

        let hashing = match config.engram_layer_ids.is_empty() {
            true => None,
            false => Some(Hashing::new(&config, &weights)?),
        };
        let layout = Layout::new(&config)?;
        let rope = Rope::new(&config)?;
        let eps = config.rms_norm_eps;
        let hidden = config.hidden_size;
        let blocks = (0..config.num_hidden_layers)
            .map(|index| {
                let block = weights.at("layers").at(index);
                let engram = match config.engram_layer_ids.iter().position(|id| *id == index) {
                    Some(order) => Some(Engram::new(&config, block.at("engram"), mesh, order)?),
                    None => None,
                };
                Ok(Block {
                    engram,
                    attn_connection: Connection::new(&block, "hc_attn", config.hc_mult, hidden)?,
                    attn_norm: RmsNorm::new(block.at("attn_norm"), hidden, eps)?,
                    attn: Attention::new(&config, block.at("attn"), mesh, index, &layout)?,
                    ffn_connection: Connection::new(&block, "hc_ffn", config.hc_mult, hidden)?,
                    ffn_norm: RmsNorm::new(block.at("ffn_norm"), hidden, eps)?,
                    ffn: Experts::new(&config, block.at("ffn"), mesh)?,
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

        let dspark = match checkpoint.drafts() > 0 && config.has_dspark() {
            true => Some(Dspark::open(
                &config,
                &weights,
                mesh,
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
            streams: Streams::new(SinkhornConfig {
                streams: HyperStreams::new(config.hc_mult, hidden),
                iterations: config.hc_sinkhorn_iters,
                norm_eps: eps,
                eps: config.hc_eps,
            }),
            layout,
            rope,
            dspark,
            carries_drafter: config.has_dspark(),
        })
    }

    fn contexts(&self) -> DeepseekV41State {
        // A context keeps a position's mark, `MARK` channels of one key and value head, and its
        // row of `plane_width` channels in each of `planes` planes. The planes are the fields of
        // the context's one layer: a page holds every plane of a block, and the programs read
        // them all through one table.
        let width = [self.layout.plane_width];
        let planes = |planes: usize| {
            let mut fields = vec![
                (KEYS, DType::Bf16, &[1, MARK][..]),
                (VALUES, DType::Bf16, &[1, MARK][..]),
            ];
            fields.extend(
                PLANE_FIELDS[..planes]
                    .iter()
                    .map(|name| (*name, DType::Bf16, &width[..])),
            );
            Context::append(1, &fields).encoded()
        };
        // DSpark's entries are a function of the target's hidden state at their own positions
        // (no `after`), written only by a forward that drafts: the draft cache.
        DeepseekV41State {
            rows: planes(self.layout.planes),
            drafter: self.carries_drafter.then(|| planes(1).draft()),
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
        // MXFP8 input, whose third of each capture is quantized as soon as it is captured.
        let held: [OnceCell<Tensor>; TARGET_LAYERS] = Default::default();
        let mut main_input = match &self.dspark {
            Some(dspark) => dspark.main_input(ids.len())?,
            None => None,
        };
        let mut captured = Captures::new(&held, main_input.as_mut());
        let mut pre = None;
        let mut pre_input = None;
        let mut final_normalized = None;
        let mut h;
        let mut step;
        let hashes;

        if let (Some(mut plan), Some(hashing)) = (engram_plan, &self.hashing) {
            // The step's hashes and every Engram layer's lookup read only the step's inputs, so
            // they start beside the forward before anything else is issued (`prologue_fork`):
            // the embedding and layer 0 do not wait behind the hash on the main stream.
            let reduce_at = plan.reduce_at();
            let first_engram_id = engram_layers[0].0;
            let uses_side = plan.uses_side_stream();

            let lookup_started =
                plan.start_hash_lookup(&engram_layers, hashing, ids, positions, offsets)?;
            let (streams, begun) = self.begin(ids, positions, offsets, &mut batch.contexts.rows)?;
            h = Some(streams);
            step = begun;
            hashes = None;

            // Phase 0: the started hash + lookup runs beside layers `0..reduce_at` and
            // `reduce_at`'s Attention on the main stream.
            let reduce_attn = {
                for layer_id in 0..reduce_at {
                    self.run_block(
                        layer_id,
                        EngramInput::None,
                        &mut h,
                        &mut pre,
                        &mut pre_input,
                        &mut final_normalized,
                        &mut captured,
                        &mut step,
                    )?;
                }
                let cur_h = h
                    .take()
                    .ok_or_else(|| Error::new("missing block input streams"))?;
                let attn = self.blocks[reduce_at].forward_attn(
                    &cur_h,
                    pre.take(),
                    pre_input.take(),
                    EngramInput::None,
                    &self.streams,
                    &mut step,
                )?;
                self.maybe_capture(reduce_at, cur_h, &mut captured)?;
                lookup_started.wait()?;
                attn
            };
            // Deterministic combined all-reduce of all Engram layers on the main stream.
            plan.reduce_lookups()?;

            // Phase 1: Overlap the first Engram layer's zero-TMEM WKV quarter + NVSwitch publish
            // with `reduce_at`'s FFN (when `tokens <= ENGRAM_PREFETCH_MAX_ROWS`).
            {
                let first_started = if uses_side {
                    Some(plan.start_wkv_publish(0, engram_layers[0].1)?)
                } else {
                    None
                };
                let tail = self.block_tail(reduce_at);
                let out = self.blocks[reduce_at].forward_ffn(reduce_attn, tail, &self.streams)?;
                Self::apply_block_out(out, &mut h, &mut pre, &mut pre_input, &mut final_normalized);
                if let Some(started) = first_started {
                    started.wait()?;
                }
            }

            // Phase 2: Consume each Engram layer (overlapping late layers `ENGRAM_LATE_LEAD`
            // blocks ahead on a branch stream when `uses_side`, or publishing inline without
            // side-stream MoE contention at larger batch sizes).
            let mut next_layer = reduce_at + 1;
            for (order, &(target_id, engram)) in engram_layers.iter().enumerate() {
                if order > 0 {
                    let lead_start = target_id.saturating_sub(ENGRAM_LATE_LEAD).max(next_layer);
                    for layer_id in next_layer..lead_start {
                        self.run_block(
                            layer_id,
                            EngramInput::None,
                            &mut h,
                            &mut pre,
                            &mut pre_input,
                            &mut final_normalized,
                            &mut captured,
                            &mut step,
                        )?;
                    }
                    if uses_side && lead_start < target_id {
                        let late_started = plan.start_wkv_publish(order, engram)?;
                        for layer_id in lead_start..target_id {
                            self.run_block(
                                layer_id,
                                EngramInput::None,
                                &mut h,
                                &mut pre,
                                &mut pre_input,
                                &mut final_normalized,
                                &mut captured,
                                &mut step,
                            )?;
                        }
                        late_started.wait()?;
                    } else {
                        for layer_id in lead_start..target_id {
                            self.run_block(
                                layer_id,
                                EngramInput::None,
                                &mut h,
                                &mut pre,
                                &mut pre_input,
                                &mut final_normalized,
                                &mut captured,
                                &mut step,
                            )?;
                        }
                    }
                } else {
                    debug_assert_eq!(next_layer, first_engram_id);
                }

                plan.publish_inline(order, engram)?;
                let cur_h = h
                    .as_ref()
                    .ok_or_else(|| Error::new("missing block input streams"))?;
                let engram_out = plan.collect_gate(order, cur_h, engram)?;
                self.run_block(
                    target_id,
                    EngramInput::Ready(engram_out),
                    &mut h,
                    &mut pre,
                    &mut pre_input,
                    &mut final_normalized,
                    &mut captured,
                    &mut step,
                )?;
                next_layer = target_id + 1;
            }

            // Phase 3: Remaining backbone layers after the last Engram layer.
            drop(plan);
            for layer_id in next_layer..self.blocks.len() {
                self.run_block(
                    layer_id,
                    EngramInput::None,
                    &mut h,
                    &mut pre,
                    &mut pre_input,
                    &mut final_normalized,
                    &mut captured,
                    &mut step,
                )?;
            }
        } else {
            let (streams, begun) = self.begin(ids, positions, offsets, &mut batch.contexts.rows)?;
            h = Some(streams);
            step = begun;
            hashes = match &self.hashing {
                Some(hashing) => Some(hashing.hash(ids, positions, offsets)?),
                None => None,
            };
            for layer_id in 0..self.blocks.len() {
                let engram_in = hashes
                    .as_ref()
                    .map_or(EngramInput::None, EngramInput::Hashes);
                self.run_block(
                    layer_id,
                    engram_in,
                    &mut h,
                    &mut pre,
                    &mut pre_input,
                    &mut final_normalized,
                    &mut captured,
                    &mut step,
                )?;
            }
        }
        drop(hashes);
        drop(pre_input);
        drop(step);

        let normalized = match final_normalized {
            Some(normed) => normed,
            None => {
                let cur_h = h.ok_or_else(|| Error::new("missing final streams"))?;
                let x = self.streams.read(&cur_h, pre.as_ref())?;
                drop((cur_h, pre));
                self.norm.forward(&x)?
            }
        };
        let chosen = if greedy(sampling) {
            self.head.greedy_argmax(&normalized, logits_rows)?
        } else {
            let logits = self.head.forward(&normalized, logits_rows)?;
            let tokens = sample(&logits, sampling)?;
            drop(logits);
            tokens
        };

        let Some(dspark) = &self.dspark else {
            return Ok(Outputs::tokens(chosen).hidden(normalized));
        };
        let is_verify = batch.function() == VERIFY;
        let parents = batch.parents;
        let draws = batch.draws;
        let drafter_ctx =
            batch.contexts.drafter.as_mut().ok_or_else(|| {
                Error::new("DSpark drafter enabled without lent `drafter` context")
            })?;
        captured.finish()?;
        let main_x = dspark.combine_hidden(&held, main_input.as_ref())?;
        drop((held, main_input));

        if is_verify {
            let tokens = ids.len();
            let mut commit = Tensor::temporary(&[tokens], DType::U32);
            let mut committed = Tensor::temporary(&[tokens], DType::U32);
            call::<Accept>(AcceptArgs {
                chosen: &chosen,
                ids,
                parents,
                offsets,
                rule: dspark.rule(),
                rates: dspark.rates(),
                draws,
                target: &Tensor::unbound(),
                draft: &Tensor::unbound(),
                draft_rows: &Tensor::unbound(),
                commit: &mut commit,
                committed: &mut committed,
            })?;
            drop(chosen);

            let proposal = dspark.propose(
                ids,
                positions,
                offsets,
                &committed,
                Some(&commit),
                &main_x,
                drafter_ctx,
                &self.embed,
                &self.head,
                &self.streams,
                &self.rope,
            )?;
            drop(main_x);
            return Ok(Outputs::tokens(committed)
                .commit(commit)
                .propose(proposal)
                .hidden(normalized));
        }

        let proposal = dspark.propose(
            ids,
            positions,
            offsets,
            &chosen,
            None,
            &main_x,
            drafter_ctx,
            &self.embed,
            &self.head,
            &self.streams,
            &self.rope,
        )?;
        drop(main_x);
        Ok(Outputs::tokens(chosen).propose(proposal).hidden(normalized))
    }

    fn compute_logits(&self, hidden: &Tensor) -> Result<Tensor> {
        self.head.project(hidden)
    }
}

impl DeepseekV41 {
    /// The step's first work on the main stream: the hyper-connection streams of `ids`, each a
    /// copy of the token's embedding, and the embedding's keys placed in the target context
    /// (`rows`) from the first stream, with the step's lent placement.
    fn begin<'s>(
        &'s self,
        ids: &Tensor,
        positions: &'s Tensor,
        offsets: &'s Tensor,
        rows: &mut Context,
    ) -> Result<(Tensor, Step<'s>)> {
        let streams = self.streams.embed(&self.embed, ids)?;
        let (tables, slots, planes) = self.place(&streams, rows)?;

        let step = Step {
            lent: Lent {
                positions,
                offsets,
                tables,
                slots,
                planes: RefCell::new(planes),
            },
            rope: &self.rope,
            selection: None,
            candidates: None,
            dedup: None,
        };
        Ok((streams, step))
    }

    fn block_tail(&self, layer_id: usize) -> BlockTail<'_> {
        let last_layer = self.blocks.len().saturating_sub(1);
        if layer_id == last_layer {
            BlockTail::FinalNorm(&self.norm)
        } else if let Some(next_block) = self.blocks.get(layer_id + 1)
            && next_block.engram.is_none()
        {
            BlockTail::NextNormQuant {
                norm: &next_block.attn_norm,
                needs_bf16_x: next_block.attn.needs_bf16_x(),
            }
        } else {
            BlockTail::PostOnly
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

    fn apply_block_out(
        out: BlockOut,
        h: &mut Option<Tensor>,
        pre: &mut Option<Spread>,
        pre_input: &mut Option<NormQuant>,
        final_normalized: &mut Option<Tensor>,
    ) {
        match out {
            BlockOut::Streams(streams) => {
                let (next, spread, next_input) = *streams;
                *h = Some(next);
                *pre = Some(spread);
                *pre_input = next_input;
            }
            BlockOut::Normalized(normed) => {
                *pre = None;
                *pre_input = None;
                *final_normalized = Some(normed);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run_block(
        &self,
        layer_id: usize,
        engram: EngramInput<'_>,
        h: &mut Option<Tensor>,
        pre: &mut Option<Spread>,
        pre_input: &mut Option<NormQuant>,
        final_normalized: &mut Option<Tensor>,
        captured: &mut Captures<'_>,
        step: &mut Step<'_>,
    ) -> Result<()> {
        let tail = self.block_tail(layer_id);
        let cur_h = h
            .take()
            .ok_or_else(|| Error::new("missing block input streams"))?;
        let out = self.blocks[layer_id].forward(
            &cur_h,
            pre.take(),
            pre_input.take(),
            engram,
            tail,
            &self.streams,
            step,
        )?;
        self.maybe_capture(layer_id, cur_h, captured)?;
        Self::apply_block_out(out, h, pre, pre_input, final_normalized);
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
        let mut planes = Vec::with_capacity(PLANES);
        let mut tables = Tensor::unbound();
        let mut slots = Tensor::unbound();
        for (plane, name) in PLANE_FIELDS.iter().enumerate() {
            let lent = evoserve::context::pages(present, 0, name)?;
            if plane == 0 {
                tables = lent.tables;
                slots = lent.slots;
            }
            planes.push(lent.blocks);
        }

        Ok((tables, slots, planes))
    }
}

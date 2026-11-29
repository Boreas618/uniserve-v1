//! The model: open, declare, next, forward (target backbone + optional DSpark speculative drafter).

use std::cell::RefCell;

use evoserve::compute::{Started, collective};
use layers::nn::{Embedding, HyperStreams, RmsNorm, SinkhornConfig, sample};
use layers::ops::{
    Accept, AcceptArgs, AllReduceArgmax, AllReduceArgmaxArgs, IndexSelect, IndexSelectArgs, KEYS,
    KvWrite, KvWriteArgs, VALUES, VocabUnpad, VocabUnpadArgs,
};
use layers::prelude::*;

use crate::attention::{Attention, Layout, Lent, PLANES, Rope};
use crate::config::Config;
use crate::dspark::{Dspark, TARGET_LAYERS};
use crate::engram::{Engram, Hashing};
use crate::hyper::{Connection, NormQuant, Partial, Spread, Streams};
use crate::kernels::{DsparkReduceArgmax, DsparkReduceArgmaxArgs, LocalArgmax, LocalArgmaxArgs};
use crate::linear::BlockScaled;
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

/// The channels of a position's key and value head of a context (`MARK = 16` BF16).
pub(crate) const MARK: usize = 16;

/// The names of a context's planes, in order: plane `p` is the field `PLANE_FIELDS[p]` of the
/// context's one layer, so every plane of a block lies in the block's one page and one table
/// names the pages of them all.
pub(crate) const PLANE_FIELDS: [&str; PLANES] = [
    "plane0", "plane1", "plane2", "plane3", "plane4", "plane5", "plane6", "plane7", "plane8",
    "plane9", "plane10", "plane11", "plane12", "plane13", "plane14", "plane15",
];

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
    hashes: Option<Tensor>,
    selection: Option<Tensor>,
    candidates: Option<Tensor>,
    dedup: Option<(usize, usize, Tensor, Tensor)>,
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
    fn forward(
        &self,
        h: &Tensor,
        pre: Option<Spread>,
        pre_input: Option<NormQuant>,
        tail: BlockTail<'_>,
        streams: &Streams,
        step: &mut Step<'_>,
    ) -> Result<BlockOut> {
        let sm100 = compute::properties().is_ok_and(|p| p.capability >= (10, 0));
        let engram_h = match (&self.engram, &step.hashes) {
            (Some(engram), Some(hashes)) => Some(engram.forward(h, hashes)?),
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
}

/// Vocabulary projection head: FP32 logits sharded across the tensor-parallel group.
pub(crate) struct Head {
    projection: BlockScaled,
    vocabulary: usize,
    ranks: usize,
    rank: usize,
}

impl Head {
    pub(crate) fn new(
        projection: BlockScaled,
        vocabulary: usize,
        ranks: usize,
        rank: usize,
    ) -> Self {
        Self {
            projection,
            vocabulary,
            ranks,
            rank,
        }
    }

    pub(crate) fn vocabulary(&self) -> usize {
        self.vocabulary
    }

    pub(crate) fn ranks(&self) -> usize {
        self.ranks
    }

    pub(crate) fn rank(&self) -> usize {
        self.rank
    }

    /// Computes only this TP rank's vocabulary shard (`[rows, shard]` FP32) with zero collectives.
    pub(crate) fn local_project(&self, hidden: &Tensor) -> Result<Tensor> {
        self.projection.forward(hidden, DType::F32)
    }

    /// Pure-greedy distributed argmax over TP-sharded logits: gathers 8 bytes/row instead of
    /// `[rows, vocab]` FP32 (eliminates 268 MB `all_gather` + `VocabUnpad` + `sampler.score`).
    pub(crate) fn greedy_argmax(&self, hidden: &Tensor, rows: &Tensor) -> Result<Tensor> {
        let count = rows.len();
        let mut gathered = Tensor::temporary(&[count, hidden.width()], hidden.dtype());
        call::<IndexSelect>(IndexSelectArgs {
            x: hidden,
            indices: rows,
            out: &mut gathered,
        })?;
        let local_logits = self.local_project(&gathered)?;
        drop(gathered);

        let shard_step = self.vocabulary.div_ceil(self.ranks);
        let rank_base = self.rank * shard_step;
        let valid_cols = shard_step.min(self.vocabulary.saturating_sub(rank_base));

        let mut tokens = Tensor::temporary(&[count], DType::U32);
        if self.ranks == 1 {
            let mut local_best = Tensor::temporary(&[count, 2], DType::I32);
            call::<LocalArgmax>(LocalArgmaxArgs {
                local_logits: &local_logits,
                out_best: &mut local_best,
                valid_cols,
                rank_base,
            })?;
            drop(local_logits);
            call::<DsparkReduceArgmax>(DsparkReduceArgmaxArgs {
                all_best: &local_best,
                out_tok: &mut tokens,
                ranks: 1,
                vocab: self.vocabulary,
            })?;
        } else {
            call::<AllReduceArgmax>(AllReduceArgmaxArgs {
                axis: Axis::Tensor.code() as usize,
                local_logits: &local_logits,
                out_tok: &mut tokens,
                valid_cols,
                rank_base,
                ranks: self.ranks,
                vocab: self.vocabulary,
            })?;
            drop(local_logits);
        }
        Ok(tokens)
    }

    pub(crate) fn forward(&self, hidden: &Tensor, rows: &Tensor) -> Result<Tensor> {
        let mut gathered = Tensor::temporary(&[rows.len(), hidden.width()], hidden.dtype());
        call::<IndexSelect>(IndexSelectArgs {
            x: hidden,
            indices: rows,
            out: &mut gathered,
        })?;

        self.project(&gathered)
    }

    pub(crate) fn project(&self, hidden: &Tensor) -> Result<Tensor> {
        let rows = hidden.len();
        let projected = self.projection.forward(hidden, DType::F32)?;

        let shards = match self.ranks {
            1 => projected,
            ranks => {
                let width = projected.width();
                let mut shards = Tensor::temporary(&[rows, width * ranks], DType::F32);
                collective::all_gather(Axis::Tensor, &projected, &mut shards)?;
                shards
            }
        };
        let mut logits = Tensor::temporary(&[rows, self.vocabulary], DType::F32);
        call::<VocabUnpad>(VocabUnpadArgs {
            projected: &shards,
            vocabulary: self.vocabulary,
            ranks: self.ranks,
            out: &mut logits,
        })?;
        Ok(logits)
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

    /// The prompt positions no step was issued for, as one prompt step; once every prompt
    /// position is issued, a verification of the token the request continues from and the
    /// drafter's proposals after it, or a decode of that token alone without a drafter. The
    /// choice reads the host's facts only (`unissued`), so it waits for no step in flight.
    fn next(&self, request: &Request) -> Option<Forward> {
        match (request.unissued(), &self.dspark) {
            (0, Some(dspark)) => Some(Forward::new("verify", dspark.drafts() as u32 + 1)),
            (0, None) => Some(Forward::new("forward", 1)),
            (left, _) => Some(Forward::new("forward", left)),
        }
    }

    fn forward(&self, batch: &mut Batch<DeepseekV41State>) -> Result<Outputs> {
        let (ids, logits_rows, sampling) = (batch.ids, batch.logits, batch.sampling);
        let (positions, offsets) = (batch.positions, batch.offsets);
        let embedded = self.embed.forward(ids)?;
        let (tables, slots, planes) = self.place(&embedded, &mut batch.contexts.rows)?;
        let mut h = Some(self.streams.expand(&embedded)?);
        drop(embedded);

        let mut step = Step {
            lent: Lent {
                positions,
                offsets,
                tables,
                slots,
                planes: RefCell::new(planes),
            },
            rope: &self.rope,
            hashes: None,
            selection: None,
            candidates: None,
            dedup: None,
        };
        if let Some(hashing) = &self.hashing {
            step.hashes = Some(hashing.hash(ids, positions, offsets)?);
        }

        // The inputs of the drafter's target layers, each in its capture slot.
        let mut captured: [Option<Tensor>; TARGET_LAYERS] = Default::default();
        let mut pre = None;
        let mut pre_input = None;
        let mut final_normalized = None;
        let last_layer = self.blocks.len().saturating_sub(1);
        for (layer_id, block) in self.blocks.iter().enumerate() {
            let tail = if layer_id == last_layer {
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
            };
            let cur_h = h
                .take()
                .ok_or_else(|| Error::new("missing block input streams"))?;
            let out = block.forward(&cur_h, pre, pre_input, tail, &self.streams, &mut step)?;
            if let Some(dspark) = &self.dspark
                && let Some(slot) = dspark.target_layers.slot(layer_id)
            {
                captured[slot] = Some(cur_h);
            }
            match out {
                BlockOut::Streams(streams) => {
                    let (next, spread, next_input) = *streams;
                    h = Some(next);
                    pre = Some(spread);
                    pre_input = next_input;
                }
                BlockOut::Normalized(normed) => {
                    pre = None;
                    pre_input = None;
                    final_normalized = Some(normed);
                }
            }
        }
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
        let chosen = if sampling.shape().len() == 2 && sampling.width() == 0 {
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
        let is_verify = batch.function() == "verify";
        let parents = batch.parents;
        let draws = batch.draws;
        let drafter_ctx =
            batch.contexts.drafter.as_mut().ok_or_else(|| {
                Error::new("DSpark drafter enabled without lent `drafter` context")
            })?;
        let main_x = dspark.combine_hidden(&captured)?;
        drop(captured);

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
    /// Binds all 16 planes of the target context (`rows`), the fields of its one layer, returning
    /// `(tables, slots, planes)`: the layer's table and slots serve every plane.
    fn place(
        &self,
        embedded: &Tensor,
        rows: &mut Context,
    ) -> Result<(Tensor, Tensor, Vec<Tensor>)> {
        let tokens = embedded.len();
        let key = embedded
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

//! The model: open, declare, next, forward.

use uniserve::compute::collective;
use uniserve::nn::{Embedding, RmsNorm, sample};
use uniserve::ops::{
    IndexSelect, IndexSelectArgs, PagedAttention, PagedAttentionArgs, VocabUnpad, VocabUnpadArgs,
};
use uniserve::prelude::*;

use crate::attention::{Attention, Layout, Lent, Rope};
use crate::config::Config;
use crate::engram::{Engram, Hashing};
use crate::hyper::{Connection, Spread, Streams};
use crate::linear::BlockScaled;
use crate::moe::Experts;

/// What one request keeps on the device.
#[derive(State)]
pub struct DeepseekV41State {
    /// Every layer's attention state and the engram history (`attention::Layout`), overwritten
    /// by every step.
    pub state: Context,
    /// The keys the base's paged attention keeps: a row of [`MARK`] channels a position,
    /// written by one call of `paged_attention` over the embeddings' leading channels. The
    /// base lays a model's memory out only around such a context (the attention state is
    /// the one above).
    pub marks: Context,
}

/// The channels of a position's row in [`DeepseekV41State::marks`].
const MARK: usize = 64;

/// One block: an optional engram lookup, then attention and the feed-forward experts, each
/// read from and written back to the token's streams through a hyper-connection.
struct Block {
    engram: Option<Engram>,
    attn_connection: Connection,
    attn_norm: RmsNorm,
    attn: Attention,
    ffn_connection: Connection,
    ffn_norm: RmsNorm,
    ffn: Experts,
}

/// What a block reads besides its streams: the batch, the rotations, the n-gram hashes and the
/// last index source's selection.
struct Step<'a> {
    lent: Lent<'a>,
    rope: &'a Rope,
    hashes: Option<Tensor>,
    selection: Option<Tensor>,
}

impl Block {
    /// The block over the streams `h` `[tokens, hc, hidden]`, its attention reading them with
    /// `pre` (the previous block's feed-forward weights): the streams after it and its own
    /// feed-forward weights.
    fn forward(
        &self,
        h: Tensor,
        pre: Option<Spread>,
        streams: &Streams,
        step: &mut Step<'_>,
    ) -> Result<(Tensor, Spread)> {
        let h = match (&self.engram, &step.hashes) {
            (Some(engram), Some(hashes)) => engram.forward(&h, hashes)?,
            _ => h,
        };

        let attn_spread = streams.spread(&self.attn_connection, &h)?;
        let x = self.attn_norm.forward(&streams.read(&h, pre.as_ref())?)?;
        drop(pre);
        let f = self
            .attn
            .forward(&x, &step.lent, step.rope, &mut step.selection)?;
        drop(x);
        let h = streams.write(&f, &h, &attn_spread)?;
        drop(f);

        let ffn_spread = streams.spread(&self.ffn_connection, &h)?;
        let x = self
            .ffn_norm
            .forward(&streams.read(&h, Some(&attn_spread))?)?;
        drop(attn_spread);
        let f = self.ffn.forward(&x)?;
        drop(x);
        Ok((streams.write(&f, &h, &ffn_spread)?, ffn_spread))
    }
}

/// The language model head: FP32 logits of the vocabulary, its rows split over the tensor
/// group.
struct Head {
    /// `[vocabulary / ranks, hidden]` BF16.
    projection: BlockScaled,
    vocabulary: usize,
    ranks: usize,
}

impl Head {
    /// The logits of the rows `rows` of `hidden`, FP32 `[rows, vocabulary]`.
    fn forward(&self, hidden: &Tensor, rows: &Tensor) -> Result<Tensor> {
        let mut gathered = Tensor::temporary(&[rows.len(), hidden.width()], hidden.dtype());
        call::<IndexSelect>(IndexSelectArgs {
            x: hidden,
            indices: rows,
            out: &mut gathered,
        })?;

        self.project(&gathered)
    }

    /// The logits of `hidden`, its rows already gathered: FP32 `[rows, vocabulary]`.
    fn project(&self, hidden: &Tensor) -> Result<Tensor> {
        let rows = hidden.len();
        let projected = self.projection.forward(hidden, DType::F32)?;

        // The group's shards of every row, side by side: rank `r`'s columns at `r · shard`.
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

/// DeepSeek-V4.1 on one rank.
pub struct DeepseekV41 {
    embed: Embedding,
    hashing: Option<Hashing>,
    blocks: Vec<Block>,
    norm: RmsNorm,
    head: Head,
    streams: Streams,
    layout: Layout,
    rope: Rope,
}

impl Model for DeepseekV41 {
    type State = DeepseekV41State;

    fn open(checkpoint: &Checkpoint, mesh: &DeviceMesh) -> Result<Self> {
        let config: Config = checkpoint.config()?;
        let weights = checkpoint.weights();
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
        let layout = Layout::new(&config, hashing.as_ref().map_or(0, Hashing::history_bytes))?;
        let rope = Rope::new(&config)?;
        let eps = config.rms_norm_eps;
        let blocks = (0..config.num_hidden_layers)
            .map(|index| {
                let block = weights.at("layers").at(index);
                let engram = match config.engram_layer_ids.iter().position(|id| *id == index) {
                    Some(order) => Some(Engram::new(&config, block.at("engram"), mesh, order)?),
                    None => None,
                };
                Ok(Block {
                    engram,
                    attn_connection: Connection::new(&block, "hc_attn")?,
                    attn_norm: RmsNorm::new(block.at("attn_norm"), eps)?,
                    attn: Attention::new(&config, block.at("attn"), mesh, index, &layout)?,
                    ffn_connection: Connection::new(&block, "hc_ffn")?,
                    ffn_norm: RmsNorm::new(block.at("ffn_norm"), eps)?,
                    ffn: Experts::new(&config, block.at("ffn"), mesh)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;

        let split = mesh.tensor;
        let ranks = split.parts as usize;
        let head = match ranks {
            1 => BlockScaled::new(weights.at("head"), Parallel::None)?,
            _ if config.vocab_size.is_multiple_of(ranks) => {
                BlockScaled::new(weights.at("head"), Parallel::Column(split))?
            }
            _ => {
                return Err(Error::new(format!(
                    "a head of {} rows over {ranks} ranks",
                    config.vocab_size
                )));
            }
        };

        Ok(Self {
            embed: Embedding::new(weights.at("embed"))?,
            hashing,
            blocks,
            norm: RmsNorm::new(weights.at("norm"), eps)?,
            head: Head {
                projection: head,
                vocabulary: config.vocab_size,
                ranks,
            },
            streams: Streams {
                hc: config.hc_mult,
                iterations: config.hc_sinkhorn_iters,
                norm_eps: eps,
                eps: config.hc_eps,
            },
            layout,
            rope,
        })
    }

    fn state(&self) -> DeepseekV41State {
        DeepseekV41State {
            state: Context::overwrite(self.layout.bytes()),
            marks: Context::append(2 * MARK * DType::Bf16.size()),
        }
    }

    fn next(&self, request: &Request) -> Option<Call> {
        // The tokens not yet computed: the rest of the prompt, or the token just sampled.
        match request.pending() {
            0 => None,
            tokens => Some(Call::new("forward", tokens)),
        }
    }

    fn forward(&self, batch: &mut Batch<DeepseekV41State>) -> Result<Outputs> {
        let (ids, logits_rows, sampling) = (batch.ids, batch.logits, batch.sampling);
        let (positions, offsets) = (batch.positions, batch.offsets);
        let embedded = self.embed.forward(ids)?;
        self.mark(&embedded, &mut batch.state.marks)?;
        let mut h = self.streams.expand(&embedded)?;
        drop(embedded);

        // The state's frames of the base's pool and each request's block of them (`past`),
        // written in place.
        let (slots, state) = batch.state.state.split();
        let mut step = Step {
            lent: Lent {
                positions,
                offsets,
                slots,
                state: std::cell::RefCell::new(state),
            },
            rope: &self.rope,
            hashes: None,
            selection: None,
        };
        if let Some(hashing) = &self.hashing {
            step.hashes = Some(hashing.hash(ids, &step.lent, self.layout.history)?);
            hashing.record(ids, &step.lent, self.layout.history)?;
        }

        let mut pre = None;
        for block in &self.blocks {
            let (next, spread) = block.forward(h, pre, &self.streams, &mut step)?;
            h = next;
            pre = Some(spread);
        }
        drop(step);

        // Every token's streams read with the last feed-forward weights and normalized: the
        // hidden states, whose rows that choose a token the head projects.
        let x = self.streams.read(&h, pre.as_ref())?;
        drop((h, pre));
        let normalized = self.norm.forward(&x)?;
        drop(x);
        let logits = self.head.forward(&normalized, logits_rows)?;
        let tokens = sample(&logits, sampling)?;

        Ok(Outputs::tokens(tokens).hidden(normalized))
    }

    /// The head's logits of normalized hidden rows, as the forward projects its chosen rows.
    fn compute_logits(&self, hidden: &Tensor) -> Result<Tensor> {
        self.head.project(hidden)
    }
}

impl DeepseekV41 {
    /// Writes each position's row of the marks context: the leading [`MARK`] channels of its
    /// embedding as one key and value head, through the base's paged attention, whose output
    /// nothing reads.
    fn mark(&self, embedded: &Tensor, marks: &mut Context) -> Result<()> {
        let tokens = embedded.len();
        let key = embedded
            .narrow(1, 0, MARK)?
            .contiguous()?
            .reshape(&[tokens, 1, MARK])?;
        let mut out = key.like();
        let (past, present) = marks.split();

        call::<PagedAttention>(PagedAttentionArgs {
            query: &key,
            key: &key,
            value: &key,
            past,
            present,
            layer: 0,
            scale: 1.0 / (MARK as f32).sqrt(),
            max_kv_len: self.layout.positions,
            out: &mut out,
        })
    }
}

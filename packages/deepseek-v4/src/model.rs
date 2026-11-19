//! The model: open, declare, next, forward.

use uniserve::nn::{Embedding, Head, RmsNorm, sample};
use uniserve::ops::{PagedAttention, PagedAttentionArgs};
use uniserve::prelude::*;

use crate::attention::{Attention, Layout, Lent, Rope};
use crate::config::Config;
use crate::hyper::{Connection, Streams};
use crate::moe::Experts;

/// What one request keeps on the device.
#[derive(State)]
pub struct DeepseekV4State {
    /// Every layer's attention state (`attention::Layout`): its window's keys, its
    /// compressor's last projections and its entries, overwritten by every step.
    pub state: Context,
    /// The keys the base's paged attention keeps: a row of [`MARK`] channels a position,
    /// written by one call of `paged_attention` over the embeddings' leading channels. The
    /// base lays a model's memory out only around such a context (the attention state is
    /// the one above).
    pub marks: Context,
}

/// The channels of a position's row in [`DeepseekV4State::marks`].
const MARK: usize = 64;

/// One block: attention and the feed-forward experts, each read from and written back to the
/// token's streams through a hyper-connection.
struct Block {
    attn_connection: Connection,
    attn_norm: RmsNorm,
    attn: Attention,
    ffn_connection: Connection,
    ffn_norm: RmsNorm,
    ffn: Experts,
}

impl Block {
    /// The block over the streams `h` `[tokens, hc, hidden]`.
    fn forward(
        &self,
        h: Tensor,
        streams: &Streams,
        lent: &Lent<'_>,
        ids: &Tensor,
        rope: &Rope,
    ) -> Result<Tensor> {
        let (x, spread) = streams.read(&self.attn_connection, &h)?;
        let x = self.attn_norm.forward(&x)?;
        let f = self.attn.forward(&x, lent, rope)?;
        drop(x);
        let h = streams.write(&f, &h, spread)?;
        drop(f);

        let (x, spread) = streams.read(&self.ffn_connection, &h)?;
        let x = self.ffn_norm.forward(&x)?;
        let f = self.ffn.forward(&x, ids)?;
        drop(x);
        streams.write(&f, &h, spread)
    }
}

/// DeepSeek-V4 on one rank.
pub struct DeepseekV4 {
    embed: Embedding,
    blocks: Vec<Block>,
    head_connection: Connection,
    norm: RmsNorm,
    /// `[vocabulary, hidden]` BF16: the logits of the rows that choose a token.
    head: Head,
    streams: Streams,
    layout: Layout,
    rope: Rope,
}

impl Model for DeepseekV4 {
    type State = DeepseekV4State;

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

        let layout = Layout::new(&config);
        let embed = Embedding::new(weights.at("embed"))?;
        let head = Head::new(weights.at("head"), config.vocab_size)?;
        let rope = Rope::new(&config)?;
        let eps = config.rms_norm_eps;
        let blocks = (0..config.num_hidden_layers)
            .map(|index| {
                let block = weights.at("layers").at(index);
                Ok(Block {
                    attn_connection: Connection::new(&block, "hc_attn")?,
                    attn_norm: RmsNorm::new(block.at("attn_norm"), eps)?,
                    attn: Attention::new(&config, block.at("attn"), mesh, index, &layout)?,
                    ffn_connection: Connection::new(&block, "hc_ffn")?,
                    ffn_norm: RmsNorm::new(block.at("ffn_norm"), eps)?,
                    ffn: Experts::new(&config, block.at("ffn"), mesh, index)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;

        Ok(Self {
            embed,
            blocks,
            head_connection: Connection::new(&weights, "hc_head")?,
            norm: RmsNorm::new(weights.at("norm"), eps)?,
            head,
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

    fn state(&self) -> DeepseekV4State {
        DeepseekV4State {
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

    fn forward(&self, batch: &mut Batch<DeepseekV4State>) -> Result<Outputs> {
        let (ids, logits_rows, sampling) = (batch.ids, batch.logits, batch.sampling);
        let (positions, offsets) = (batch.positions, batch.offsets);
        let embedded = self.embed.forward(ids)?;
        self.mark(&embedded, &mut batch.state.marks)?;
        let mut h = self.streams.expand(&embedded)?;
        drop(embedded);

        // The state pool and each request's row of it (`past`), written in place.
        let (slots, state) = batch.state.state.split();
        let lent = Lent {
            positions,
            offsets,
            slots,
            state: std::cell::RefCell::new(state),
        };
        for block in &self.blocks {
            h = block.forward(h, &self.streams, &lent, ids, &self.rope)?;
        }

        // Every token's streams reduced by the head's connection and normalized: the hidden
        // states, whose rows that choose a token the head projects.
        let x = self.streams.head(&self.head_connection, &h)?;
        drop(h);
        let normalized = self.norm.forward(&x)?;
        drop(x);
        let logits = self.head.forward(&normalized, logits_rows)?;
        let tokens = sample(&logits, sampling)?;

        Ok(Outputs::tokens(tokens).hidden(normalized))
    }
}

impl DeepseekV4 {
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

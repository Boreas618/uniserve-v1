//! Qwen3.8 Flash Next's multi-token-prediction drafter (`mtp.*`), one pass of the shared
//! drafting chain (`layers::nn::MtpChain`).
//!
//! ```text
//! e'   = fc_embedding(gemma(embed_tokens(ids); pre_fc_norm_embedding))          [tokens, H]
//! S0_c = fc_hidden(gemma(S; pre_fc_norm_hidden)_c) + e'      one RMS over all C · H values of S
//! S'   = layer(S0)        one attention decoder layer without a PLE layer, its pending folded
//! draft = argmax lm_head(mix(norm(S'; hyper_connection_mixer)))
//! ```
//!
//! `S` is the decoder stack's streams of the token before each id (the target's output rows), or
//! the previous pass's `S'`, so a chained pass reads its predecessor's streams. The drafter keeps
//! its own draft cache (its keys, values and index keys) and its own indexer ring; it reads the
//! model's embedding and head (the checkpoints carry no drafter copy of either).

use hlse::context;
use layers::nn::{
    Columns, Embedding, FUSED_STEP_TOKENS, Head, HyperConnection, HyperStreams,
    IndexedAttentionBlock, IndexedShape, Linear, MtpChain, MtpStep, Pass, RmsNorm, StreamShape,
};
use layers::ops::KEYS;
use layers::prelude::*;
use layers::quantization::Quantization;

use crate::attention::Placement;
use crate::config::{LayerType, TextConfig};
use crate::layer::{DecoderLayer, LayerContexts};
use crate::rope::Rope;

/// The rows of the drafter's indexer ring. A chained pass writes the raw keys of its `drafts − 1`
/// drafts past the last token that stands, and the next step's first token reads the
/// `compress_ratio − 1` rows before it, so the ring holds `drafts + compress_ratio − 2` rows at
/// once: eight rows serve up to six drafts at a ratio of four. The ring is declared whatever the
/// deployment drafts, so its layout does not follow the draft count.
pub const RING_CAPACITY: usize = 8;

/// The drafter's contexts in a step: its draft cache and its indexer ring.
pub struct DraftContexts<'a> {
    pub cache: &'a mut Context,
    pub ring: &'a mut Context,
}

/// The drafter of a Qwen3.8 Flash Next checkpoint.
pub struct Mtp {
    pre_fc_norm_embedding: RmsNorm,
    /// One zero-centred RMS norm over all `C · H` values of the streams.
    pre_fc_norm_hidden: RmsNorm,
    fc_embedding: Linear,
    fc_hidden: Linear,
    layer: DecoderLayer,
    /// Fused SM100a attention and hyper-connection stages for the drafter's layer, used on
    /// decode, verification, and chained passes up to [`FUSED_STEP_TOKENS`] tokens.
    fused_attention: Option<Box<IndexedAttentionBlock>>,
    /// The read-out of the drafter's streams: its norm and mix, without combine logits.
    hyper_connection_mixer: HyperConnection,
    streams: usize,
    hidden: usize,
    chain: MtpChain,
}

impl Mtp {
    /// Opens the drafter at `mtp` of `checkpoint` for `drafts` chained proposals, at the rank
    /// `mesh` places.
    ///
    /// # Errors
    ///
    /// A checkpoint of other than one drafter layer, more drafts than the drafter's ring holds,
    /// or weights the checkpoint lacks.
    pub fn open(
        text: &TextConfig,
        checkpoint: &Checkpoint,
        quantization: &Quantization,
        mesh: &DeviceMesh,
        drafts: usize,
    ) -> Result<Self> {
        if text.mtp_num_hidden_layers != 1 {
            return Err(Error::new(format!(
                "Qwen3.8 Flash Next's drafter is one layer, and the checkpoint declares {}",
                text.mtp_num_hidden_layers
            )));
        }
        let ratio = text.indexer_compress_ratio;
        if drafts + ratio > RING_CAPACITY + 2 {
            return Err(Error::new(format!(
                "{drafts} drafts a step: the drafter's ring of {RING_CAPACITY} rows holds the \
                 raw keys of at most {} drafts at a compress ratio of {ratio}",
                RING_CAPACITY + 2 - ratio
            )));
        }

        let mtp = checkpoint.weights(text.dtype).at("mtp");
        let (hidden, streams) = (text.hidden_size, text.hc_count);
        let eps = text.rms_norm_eps;
        let pre_fc_norm_embedding = RmsNorm::centred(mtp.at("pre_fc_norm_embedding"), hidden, eps)?;
        let chain = MtpChain::open(
            checkpoint,
            drafts,
            text.vocab_size,
            pre_fc_norm_embedding.weight(),
        )?;

        let layer_weights = mtp.at("layers").at(0);
        let stream_shape = StreamShape {
            streams,
            hidden,
            rank: text.hc_lowrank,
        };
        let attention_shape = IndexedShape {
            heads: text.num_attention_heads,
            kv_heads: text.num_key_value_heads,
            head_dim: text.head_dim,
            index_heads: text.indexer_n_heads,
            index_dim: text.indexer_head_dim,
            ratio: text.indexer_compress_ratio,
            budget: text.indexer_budget,
            capacity: RING_CAPACITY,
        };
        let fused_attention =
            match IndexedAttentionBlock::serves(stream_shape, attention_shape, eps, mesh)? {
                true => Some(Box::new(IndexedAttentionBlock::new(
                    layer_weights.clone(),
                    stream_shape,
                    attention_shape,
                    mesh,
                )?)),
                false => None,
            };

        Ok(Self {
            pre_fc_norm_hidden: RmsNorm::centred(
                mtp.at("pre_fc_norm_hidden"),
                streams * hidden,
                eps,
            )?,
            pre_fc_norm_embedding,
            fc_embedding: Linear::new(
                mtp.at("fc_embedding"),
                quantization,
                hidden,
                hidden,
                Parallel::None,
            )?,
            fc_hidden: Linear::new(
                mtp.at("fc_hidden"),
                quantization,
                hidden,
                hidden,
                Parallel::None,
            )?,
            // The drafter's layer is an attention layer of its own contexts (ordinal 0) without
            // a PLE layer, outside the stack's routed blocks.
            layer: DecoderLayer::new(
                text,
                layer_weights,
                quantization,
                mesh,
                (LayerType::FullAttention, 0, None),
                (String::new(), RING_CAPACITY),
            )?,
            fused_attention,
            hyper_connection_mixer: HyperConnection::new(
                mtp.at("hyper_connection_mixer"),
                quantization,
                (hidden, streams, text.hc_lowrank),
                eps,
                false,
            )?,
            streams,
            hidden,
            chain,
        })
    }

    /// The drafting chain over this drafter.
    pub fn chain(&self) -> &MtpChain {
        &self.chain
    }

    /// Whether this drafter carries the fused SM100a attention block.
    pub fn has_fused_attention(&self) -> bool {
        self.fused_attention.is_some()
    }

    /// One pass of the drafter over the tokens `ids` after the rows `hidden` (the target's
    /// streams, or the previous pass's): its input streams fused from the target's `embedding`,
    /// then its layer at the pass's coordinates under `rope`, with the fused attention block where
    /// `fused` states the pass meets its bounds and the drafter holds it. Returns the layer's
    /// output folded into its streams, `[tokens, C · H]`.
    fn step_layer(
        &self,
        (embedding, rope): (&Embedding, &Rope),
        fused: bool,
        ids: &Tensor,
        hidden: &Tensor,
        pass: Pass<'_>,
        contexts: &mut DraftContexts<'_>,
    ) -> Result<Tensor> {
        let tokens = ids.len();
        let streams = self.fuse(embedding, ids, hidden)?;

        // The pass's columns: the step's own in the entry pass (its rows' offsets and the
        // positions they have seen), one token a row at the chain's positions in a chained pass,
        // masking `live` off for padding rows (`queries[e] == 0`).
        let columns = match pass.is_entry() {
            true => {
                let (past, present) = contexts.cache.split();
                let offsets = context::pages(present, 0, KEYS)?.offsets;
                Columns::new(&offsets, past, tokens)?
            }
            false => Columns::with_queries(pass.offsets, pass.lengths, pass.queries, tokens)?,
        };

        if fused && let Some(attn) = &self.fused_attention {
            let (streams, moe_input, logits) = attn.forward(
                &streams,
                None,
                &columns,
                (rope.rotary().inv_freq(), rope.axes()),
                contexts.cache,
                contexts.ring,
                0,
                (
                    pass.lengths,
                    pass.offsets,
                    pass.queries,
                    pass.slots,
                    pass.last,
                ),
            )?;
            let output = self.layer.feed_forward(&moe_input)?;
            return HyperConnection::combine(&streams, &output, &logits, self.streams);
        }

        let coordinates = rope.coordinates(pass.positions)?;
        let placement = Placement {
            lengths: pass.lengths,
            offsets: pass.offsets,
            queries: pass.queries,
            slots: pass.slots,
            ring: pass.last,
        };

        let contexts = LayerContexts {
            kv: &mut *contexts.cache,
            ring: &mut *contexts.ring,
            recurrent: None,
        };
        let (streams, output, logits) = self.layer.forward(
            streams,
            None,
            pass.rope,
            rope.rotary(),
            &coordinates,
            &columns,
            None,
            contexts,
            (false, placement),
        )?;
        HyperConnection::combine(&streams, &output, &logits, self.streams)
    }

    /// The read-out of the drafter's streams `hidden`: their norm and mix, without combine
    /// logits.
    fn read_out(&self, hidden: &Tensor) -> Result<Tensor> {
        self.hyper_connection_mixer.norm_mix(hidden)
    }

    /// The drafter's input streams `S0`, `[tokens, C · H]`, of the tokens `ids` after the rows of
    /// `streams`: each stream of the normalized streams projected by `fc_hidden`, plus the
    /// projected embedding (the target's `embedding` of `ids`), in FP32 and rounded once.
    fn fuse(&self, embedding: &Embedding, ids: &Tensor, streams: &Tensor) -> Result<Tensor> {
        let tokens = ids.len();
        let (count, hidden) = (self.streams, self.hidden);

        let embedded = embedding.forward(ids)?;
        let embedded = self
            .fc_embedding
            .forward(&self.pre_fc_norm_embedding.forward(&embedded)?)?;

        let normalized = self.pre_fc_norm_hidden.forward(streams)?;
        let projected = self
            .fc_hidden
            .forward(&normalized.reshape(&[tokens * count, hidden])?)?;
        drop(normalized);

        HyperStreams::new(count, hidden)
            .add_broadcast(&projected.reshape(&[tokens, count * hidden])?, &embedded)
    }
}

/// The drafter beside the target's embedding, rotation and head, which it shares: what one pass
/// of the shared chain computes.
pub struct Drafting<'a> {
    pub mtp: &'a Mtp,
    pub embedding: &'a Embedding,
    pub head: &'a Head,
    pub rope: &'a Rope,
    /// Whether the target's entry step meets the fused operators' bounds (at most four tokens per
    /// request and at most [`FUSED_STEP_TOKENS`] tokens on a tensor axis with symmetric buffers).
    pub entry_fused: bool,
    /// Whether the tensor axis has symmetric buffers over its ranks (so chained passes, which
    /// always carry one token per row, may use the fused attention block whenever `tokens <=
    /// FUSED_STEP_TOKENS`).
    pub symmetric: bool,
}

impl<'c> MtpStep<DraftContexts<'c>> for Drafting<'_> {
    fn cache<'s>(&self, contexts: &'s mut DraftContexts<'c>) -> &'s mut Context {
        contexts.cache
    }

    fn step(
        &self,
        ids: &Tensor,
        hidden: &Tensor,
        pass: Pass<'_>,
        contexts: &mut DraftContexts<'c>,
    ) -> Result<Tensor> {
        // The entry pass computes with the fused attention block where the target's entry step
        // met its bounds; a chained pass, one token a row, where the tensor axis has symmetric
        // buffers and the pass is at most [`FUSED_STEP_TOKENS`] tokens.
        let fused = match pass.is_entry() {
            true => self.entry_fused,
            false => self.symmetric && ids.len() <= FUSED_STEP_TOKENS,
        };

        self.mtp.step_layer(
            (self.embedding, self.rope),
            fused,
            ids,
            hidden,
            pass,
            contexts,
        )
    }

    fn greedy(&self, hidden: &Tensor) -> Result<Tensor> {
        let mixed = self.mtp.read_out(hidden)?;

        self.head.greedy_argmax_rows(&mixed)
    }

    fn rope(&self, positions: &Tensor) -> Result<(Tensor, Tensor)> {
        self.rope.forward(positions)
    }

    fn needs_chained_rope(&self, rows: usize) -> bool {
        !(self.symmetric && rows <= FUSED_STEP_TOKENS && self.mtp.has_fused_attention())
    }
}

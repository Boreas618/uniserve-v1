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
    Columns, Embedding, Head, HyperConnection, HyperStreams, Linear, MtpChain, MtpStep, Pass,
    RmsNorm, Rotary,
};
use layers::ops::KEYS;
use layers::prelude::*;
use layers::quantization::Quantization;

use crate::attention::AttentionMetadata;
use crate::config::{LayerType, TextConfig};
use crate::fused::{FUSED_STEP_TOKENS, IndexedAttentionBlock};
use crate::layer::{DecoderLayer, LayerContexts};

/// Maximum ring row count supported by the fused SM100a indexed-attention kernel
/// (`IndexedAttentionBlock::serves`). Keeping this as a layout floor lets deployments toggle
/// speculation up to `FUSED_RING_FLOOR + 2 - compress_ratio` drafts without changing KV/ring
/// layout (staying on an in-process `generation` update), while larger draft counts automatically
/// size the ring to `drafts + compress_ratio - 2` on the general unfused layer path.
const FUSED_RING_FLOOR: usize = 8;

/// Computes the drafter's indexer ring row count for `drafts` chained proposals at
/// `compress_ratio`.
///
/// A chained pass writes the raw keys of its `drafts - 1` drafts past the last standing token,
/// and the next step's first token reads the `compress_ratio - 1` rows before it, requiring
/// `drafts + compress_ratio - 2` rows at once (and at least `compress_ratio` rows). Flooring at
/// [`FUSED_RING_FLOOR`] keeps the context layout invariant across `drafts = 0..=6` at ratio 4 so
/// toggling speculation stays a `generation` update.
#[must_use]
pub const fn ring_capacity(drafts: usize, compress_ratio: usize) -> usize {
    let required = drafts.saturating_add(compress_ratio).saturating_sub(2);
    let min_for_ratio = if required < compress_ratio {
        compress_ratio
    } else {
        required
    };
    if min_for_ratio < FUSED_RING_FLOOR {
        FUSED_RING_FLOOR
    } else {
        min_for_ratio
    }
}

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
    /// A checkpoint of other than one drafter layer, or weights the checkpoint lacks.
    pub fn open(
        text: &TextConfig,
        checkpoint: &Checkpoint,
        quantization: &Quantization,
        mesh: &DeviceMesh,
        drafts: usize,
    ) -> Result<Self> {
        text.mtp.expect_layers("Qwen4-Exp", 1)?;
        let capacity = ring_capacity(drafts, text.indexer.indexer_compress_ratio);

        let mtp = checkpoint.weights(text.dtype).at("mtp");
        let (hidden, streams) = (text.hidden_size, text.hyper.hc_count);
        let eps = text.rms_norm_eps;
        let pre_fc_norm_embedding = RmsNorm::centred(mtp.at("pre_fc_norm_embedding"), hidden, eps)?;
        let chain = MtpChain::open(
            checkpoint,
            drafts,
            text.vocab_size,
            pre_fc_norm_embedding.weight(),
        )?;

        let layer_weights = mtp.at("layers").at(0);
        let stream_shape = text.hyper.stream_shape(hidden);
        let attention_shape = text.indexer.shape(
            text.attention,
            text.rotary_dim(),
            text.rope_parameters.mrope_axes(),
            capacity,
        );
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
                (String::new(), capacity),
            )?,
            fused_attention,
            hyper_connection_mixer: HyperConnection::new(
                mtp.at("hyper_connection_mixer"),
                quantization,
                (hidden, streams, text.hyper.hc_lowrank),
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
        (embedding, rope): (&Embedding, &Rotary),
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
                (rope.inv_freq(), rope.axes()),
                (contexts.cache, contexts.ring, 0),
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
        let placement = AttentionMetadata {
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
            (streams, None),
            (pass.rope, rope, &coordinates),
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
pub struct SharedDrafter<'a> {
    pub mtp: &'a Mtp,
    pub embedding: &'a Embedding,
    pub head: &'a Head,
    pub rope: &'a Rotary,
    /// Whether the target's entry step meets the fused operators' bounds (at most four tokens per
    /// request and at most [`FUSED_STEP_TOKENS`] tokens on a tensor axis with symmetric buffers).
    pub entry_fused: bool,
    /// Whether the tensor axis has symmetric buffers over its ranks (so chained passes, which
    /// always carry one token per row, may use the fused attention block whenever `tokens <=
    /// FUSED_STEP_TOKENS`).
    pub symmetric: bool,
}

impl<'c> MtpStep<DraftContexts<'c>> for SharedDrafter<'_> {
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

    fn logits(&self, hidden: &Tensor) -> Result<Tensor> {
        let mixed = self.mtp.read_out(hidden)?;

        self.head.project(&mixed)
    }

    fn rope(&self, positions: &Tensor) -> Result<(Tensor, Tensor)> {
        self.rope.forward(positions)
    }

    fn needs_chained_rope(&self, rows: usize) -> bool {
        !(self.symmetric && rows <= FUSED_STEP_TOKENS && self.mtp.has_fused_attention())
    }
}

#[cfg(test)]
mod tests {
    use super::ring_capacity;

    #[test]
    fn ring_capacity_keeps_fused_floor_and_grows_for_higher_draft_counts() {
        for drafts in 0..=6 {
            assert_eq!(ring_capacity(drafts, 4), 8, "drafts={drafts}");
        }
        assert_eq!(ring_capacity(7, 4), 9);
        assert_eq!(ring_capacity(10, 4), 12);
        assert_eq!(ring_capacity(0, 12), 12);
    }
}

//! The model: open, declare, next, forward.

use hlse::compute::collective;
use hlse::context::{self, AxisRange};
use layers::nn::{
    Columns, Embedding, Head, HyperConnection, HyperStreams, MtpStepInputs, Rotary, kv_split,
    ngram_context, sample, token_history,
};
use layers::ops::MATRICES;
use layers::prelude::*;
use layers::step::{VERIFY, greedy, next_step};

use crate::attention::AttentionMetadata;
use crate::config::{Config, LayerType, TextConfig};
use crate::fused::{FUSED_SPAN, FUSED_STEP_TOKENS};
use crate::layer::{DecoderLayer, LayerContexts};
use crate::mtp::{DraftContexts, Mtp, SharedDrafter};

/// What one request keeps on the device.
pub struct Qwen4ExpState {
    /// The attention layers' keys, values and index keys: one position a token, never changed
    /// once written.
    pub kv: Context,
    /// The gated delta layers' state: each layer's last convolution inputs and its matrices,
    /// overwritten by every step.
    pub gdn: Context,
    /// The PLE layers' convolution windows: each layer's last inputs, overwritten by every step.
    pub ple: Context,
    /// The indexers' rings: each attention layer's most recent raw index keys and their rotary
    /// coordinates, overwritten by every step.
    pub ring: Context,
    /// The multi-token-prediction drafter's keys, values and index keys (its draft cache), and
    /// its indexer's ring, declared when the checkpoint carries the drafter
    /// (`mtp_num_hidden_layers`), whether or not the deployment speculates.
    pub mtp: Option<(Context, Context)>,
}

impl Contexts for Qwen4ExpState {
    fn named(&mut self) -> Vec<(&'static str, &mut Context)> {
        let mut contexts = vec![
            ("kv", &mut self.kv),
            ("gdn", &mut self.gdn),
            ("ple", &mut self.ple),
            ("ring", &mut self.ring),
        ];
        if let Some((cache, ring)) = &mut self.mtp {
            contexts.push(("mtp", cache));
            contexts.push(("mtp_ring", ring));
        }
        contexts
    }
}

/// Qwen3.8 Flash Next's language model on one rank.
pub struct Qwen4Exp {
    config: TextConfig,
    embed_tokens: Embedding,
    layers: Vec<DecoderLayer>,
    /// The read-out of the streams: its norm and mix, without combine logits.
    hyper_connection_mixer: HyperConnection,
    lm_head: Head,
    /// The sectioned rotation of every step, over the time, row and column coordinates, which
    /// the drafter shares.
    rope: Rotary,
    /// The key/value heads slice this rank keeps of every attention layer.
    kv_heads: AxisRange,
    /// The tensor split the rank's gated delta layers split their heads over.
    tensor: Split,
    /// The element type of the activations the recurrent contexts keep.
    dtype: DType,
    /// The multi-token-prediction drafter, loaded when the deployment drafts
    /// (`checkpoint.drafts() > 0`).
    mtp: Option<Mtp>,
    /// Whether the checkpoint carries a drafter, whose draft cache and ring are declared whether
    /// or not it is loaded.
    drafter: bool,
}

impl Qwen4Exp {
    /// Whether the step of `tokens` tokens is one the layers' fused operators serve: a forward
    /// whose tensor axis has symmetric buffers over its ranks, which the operators reduce
    /// through (each fused layer was built for the axis's rank shape), and a stride of at most [`FUSED_SPAN`] tokens a request (a decode, a
    /// verification) of at most [`FUSED_STEP_TOKENS`] tokens, read from the span the base lends
    /// the gated delta state's field. A packed step (a prompt, chunked or not), and a forward
    /// that meets no other rank, take the modules.
    fn fused_step(&self, state: &mut Qwen4ExpState, tokens: usize) -> Result<bool> {
        if !self.layers.iter().any(DecoderLayer::is_fused)
            || self.config.layers_of(LayerType::LinearAttention) == 0
            || tokens > FUSED_STEP_TOKENS
            || collective::symmetric_ranks(Axis::Tensor)?.is_none()
        {
            return Ok(false);
        }
        let (_, present) = state.gdn.split();
        let span = context::field(present, 0, MATRICES)?.span;
        Ok((1..=FUSED_SPAN).contains(&span))
    }

    /// The decoder stack over the step's embeddings `hidden`, `[tokens, H]`, which every stream
    /// opens as: the streams after the last layer's output is folded in, `[tokens, C · H]`.
    pub fn decode(
        &self,
        hidden: Tensor,
        (ids, offsets, positions): (&Tensor, &Tensor, &Tensor),
        state: &mut Qwen4ExpState,
    ) -> Result<Tensor> {
        let fused = self.fused_step(state, hidden.len())?;
        let unbound = Tensor::unbound();
        let all_fused = fused && self.layers.iter().all(DecoderLayer::is_fused);
        let entry_rope = match all_fused {
            true => None,
            false => {
                let coordinates = self.rope.coordinates(positions)?;
                let (cos, sin) = self.rope.forward(&coordinates)?;
                Some((coordinates, cos, sin))
            }
        };
        let (coords_ref, rope_refs) = match &entry_rope {
            Some((c, cos, sin)) => (c, (cos, sin)),
            None => (&unbound, (&unbound, &unbound)),
        };
        self.decode_with_rope(hidden, (ids, offsets), coords_ref, rope_refs, fused, state)
    }

    fn decode_with_rope(
        &self,
        hidden: Tensor,
        (ids, offsets): (&Tensor, &Tensor),
        coordinates: &Tensor,
        rope: (&Tensor, &Tensor),
        fused: bool,
        state: &mut Qwen4ExpState,
    ) -> Result<Tensor> {
        let tokens = hidden.len();
        let streams = self.config.hyper.hc_count;

        // An appended context's past half is each entry's length.
        let columns = Columns::new(offsets, state.kv.split().0, tokens)?;
        let context = match self.layers.iter().any(DecoderLayer::has_ple) {
            true => {
                let before =
                    token_history(self.config.ple.history(), self.config.eos_token_id as usize)?;
                Some(ngram_context(ids, &before, &columns.entry, &columns.index)?)
            }
            false => None,
        };

        let mut residual =
            HyperStreams::new(streams, self.config.hidden_size).expand_flat(&hidden)?;
        drop(hidden);
        let mut pending: Option<(Tensor, Tensor)> = None;
        let unbound = Tensor::unbound();
        for (index, layer) in self.layers.iter().enumerate() {
            let contexts = LayerContexts {
                kv: &mut state.kv,
                ring: &mut state.ring,
                recurrent: Some((&mut state.gdn, &mut state.ple)),
            };
            let (folded, output, logits) = layer
                .forward(
                    (residual, pending.take()),
                    (rope, &self.rope, coordinates),
                    &columns,
                    context.as_ref(),
                    contexts,
                    (fused, AttentionMetadata::step(&unbound)),
                )
                .map_err(|error| {
                    Error::new(format!(
                        "decoder layer {index} ({tokens} tokens, fused {fused}): {error}"
                    ))
                })?;
            (residual, pending) = (folded, Some((output, logits)));
        }

        // The last layer's output is folded in by the read-out.
        match pending {
            Some((output, logits)) => {
                HyperConnection::combine(&residual, &output, &logits, streams)
            }
            None => Ok(residual),
        }
    }
}

impl Model for Qwen4Exp {
    type Contexts = Qwen4ExpState;

    fn open(checkpoint: &Checkpoint, mesh: &DeviceMesh) -> Result<Self> {
        let config: Config = checkpoint.config()?;
        let (text, quantization) = (config.text_config, config.quantization);
        let quantization = &quantization;
        let dtype = text.dtype;
        let weights = checkpoint.weights(dtype).at("model").at("language_model");
        text.validate()?;

        // The layers are split over tensor and expert ranks alone: the hyper-connected streams
        // and the recurrent scans read every row of a request on one stage. Over a tensor split
        // a rank holds its share of the vocabulary, of the attention and gated delta heads, of
        // the shared expert and of the n-gram table; the hyper-connections and the indexers are
        // replicated.
        if mesh.pipeline.parts > 1 || mesh.sequence.parts > 1 {
            return Err(Error::new(format!(
                "a pipeline split over {} stages or a sequence split over {} members: the layers \
                 are split over tensor and expert ranks alone",
                mesh.pipeline.parts, mesh.sequence.parts
            )));
        }

        // A layer's ordinal counts the layers of its own kind before it: its layer of the
        // contexts its mixer reads.
        let layers = text
            .layer_kinds()
            .into_iter()
            .map(|(index, kind, ordinal, ple)| {
                DecoderLayer::new(
                    &text,
                    weights.at("layers").at(index),
                    quantization,
                    mesh,
                    (kind, ordinal, ple),
                    (
                        format!("layers.{index}.mlp.experts"),
                        text.indexer.ring_capacity(),
                    ),
                )
            })
            .collect::<Result<Vec<_>>>()?;
        // Replicate the untied input embedding table across tensor-parallel ranks (773 MB BF16)
        // to avoid four `all_reduce` collectives per speculative step (target + three MTP passes).
        let embed_tokens = Embedding::new(
            weights.at("embed_tokens"),
            text.vocab_size,
            text.hidden_size,
        )?;
        // The key/value heads a rank holds: its share, or the one head its consecutive ranks
        // share when the split exceeds them. The gated delta layers' state is the rank's share
        // of their heads; the PLE windows and the rings are every rank's whole.
        let kv = kv_split(
            mesh.tensor,
            text.attention.num_attention_heads,
            text.attention.num_key_value_heads,
        )?;
        let kv_heads = AxisRange::of(kv, text.attention.num_key_value_heads);

        // The drafter reads the model's embedding and head; it is loaded only when the
        // deployment drafts, its contexts declared whenever the checkpoint carries it.
        let drafts = checkpoint.drafts();
        let drafter = text.mtp.enabled();
        let mtp = match drafts {
            0 => None,
            _ => Some(Mtp::open(&text, checkpoint, quantization, mesh, drafts)?),
        };

        let head = match text.tie_word_embeddings {
            true => weights.at("embed_tokens"),
            false => checkpoint.weights(dtype).at("lm_head"),
        };

        Ok(Self {
            mtp,
            drafter,
            hyper_connection_mixer: HyperConnection::new(
                weights.at("hyper_connection_mixer"),
                quantization,
                (text.hidden_size, text.hyper.hc_count, text.hyper.hc_lowrank),
                text.rms_norm_eps,
                false,
            )?,
            lm_head: Head::vocab_parallel(
                head,
                quantization,
                text.hidden_size,
                text.vocab_size,
                mesh.tensor,
            )?,
            rope: text.rotary()?,
            kv_heads,
            tensor: mesh.tensor,
            dtype,
            embed_tokens,
            layers,
            config: text,
        })
    }

    fn contexts(&self) -> Qwen4ExpState {
        let drafts = self.mtp.as_ref().map_or(0, |mtp| mtp.chain().drafts());
        Qwen4ExpState {
            kv: self.config.attention_context(self.kv_heads, self.dtype),
            gdn: self.config.gated_delta_context(self.tensor, self.dtype),
            ple: self.config.ple_context(self.dtype),
            ring: self.config.ring_context(self.dtype),
            mtp: self.drafter.then(|| {
                (
                    layers::nn::draft_cache(
                        self.config
                            .attention_layers_context(1, self.kv_heads, self.dtype),
                        drafts,
                    ),
                    self.config.rings_context(
                        1,
                        crate::mtp::ring_capacity(
                            drafts,
                            self.config.indexer.indexer_compress_ratio,
                        ),
                        self.dtype,
                    ),
                )
            }),
        }
    }

    /// The prompt positions no step was issued for, then a verification of the MTP drafter's
    /// proposals, or a decode without a drafter ([`next_step`]).
    fn next(&self, request: &Request) -> Option<Forward> {
        let drafts = self.mtp.as_ref().map(|mtp| mtp.chain().drafts());
        Some(next_step(request, drafts))
    }

    fn forward(&self, batch: &mut Batch<Qwen4ExpState>) -> Result<Outputs> {
        let hidden = self.embed_tokens.forward(batch.ids)?;
        let entry_fused = self.fused_step(batch.contexts, hidden.len())?;
        let needs_entry_rope = !entry_fused
            || !self.layers.iter().all(DecoderLayer::is_fused)
            || self.mtp.as_ref().is_some_and(|m| !m.has_fused_attention());
        let unbound = Tensor::unbound();
        let entry_rope = match needs_entry_rope {
            true => {
                let coordinates = self.rope.coordinates(batch.positions)?;
                let (cos, sin) = self.rope.forward(&coordinates)?;
                Some((coordinates, cos, sin))
            }
            false => None,
        };
        let (coords_ref, rope_refs) = match &entry_rope {
            Some((c, cos, sin)) => (c, (cos, sin)),
            None => (&unbound, (&unbound, &unbound)),
        };
        let streams = self.decode_with_rope(
            hidden,
            (batch.ids, batch.offsets),
            coords_ref,
            rope_refs,
            entry_fused,
            batch.contexts,
        )?;

        let verify = batch.function() == VERIFY;
        let reads_logits = verify
            && self
                .mtp
                .as_ref()
                .is_some_and(|mtp| mtp.chain().reads_distributions());
        // The read-out is row-wise, so it runs on the rows whose tokens are chosen.
        let rows = streams.take(batch.logits, 0)?;
        let (chosen, target_logits) = if !reads_logits && greedy(batch.sampling) {
            let mixed = self.hyper_connection_mixer.norm_mix(&rows)?;
            (self.lm_head.greedy_argmax_rows(&mixed)?, None)
        } else {
            let logits = self.compute_logits(&rows)?;
            let chosen = sample(&logits, batch.sampling)?;
            (chosen, Some(logits))
        };
        drop(rows);

        let Some(mtp) = &self.mtp else {
            drop((entry_rope, target_logits));
            return Ok(Outputs::tokens(chosen).hidden(streams));
        };

        // The drafter reads the streams the stack leaves, at the step's own rotation.
        let symmetric = entry_fused || collective::symmetric_ranks(Axis::Tensor)?.is_some();
        let (cache, ring) = batch
            .contexts
            .mtp
            .as_mut()
            .ok_or_else(|| Error::new("a drafter whose draft cache the step lends none of"))?;
        let mut contexts = DraftContexts { cache, ring };
        let drafter = SharedDrafter {
            mtp,
            embedding: &self.embed_tokens,
            head: &self.lm_head,
            rope: &self.rope,
            entry_fused,
            symmetric,
        };
        let inputs = MtpStepInputs {
            is_verify: verify,
            ids: batch.ids,
            following: batch.following,
            logits: batch.logits,
            parents: batch.parents,
            positions: batch.positions,
            entry_rope: rope_refs,
            offsets: batch.offsets,
            sampling: batch.sampling,
            draws: batch.draws,
            draft: batch.draft,
            draft_rows: batch.draft_rows,
        };
        let outputs = mtp.chain().finish_step(
            &drafter,
            &inputs,
            streams,
            (chosen, target_logits),
            &mut contexts,
        )?;
        drop(entry_rope);
        Ok(outputs)
    }

    /// The logits of `rows`, rows of the streams `[rows, C · H]` the forward returns, normalized
    /// and mixed by the read-out first.
    fn compute_logits(&self, rows: &Tensor) -> Result<Tensor> {
        let mixed = self.hyper_connection_mixer.norm_mix(rows)?;

        self.lm_head.project(&mixed)
    }
}

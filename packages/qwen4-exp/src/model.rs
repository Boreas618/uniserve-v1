//! The model: open, declare, next, forward.

use uniserve::nn::{
    Embedding, GatedDeltaNet, Head, Linear, Mlp, Moe, Rotary, Routing, SparseMoe, sample,
};
use uniserve::ops::{TokenHistory, TokenHistoryArgs};
use uniserve::prelude::*;

use crate::attention::Attention;
use crate::config::{Config, LayerType, TextConfig};
use crate::hyper::HyperConnection;
use crate::ngram::PleLayer;
use crate::step::{Columns, ngram_context};

/// What one request keeps on the device.
#[derive(State)]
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
}

/// What a decoder layer mixes its tokens with.
enum Mixer {
    Attention(Attention),
    Linear(GatedDeltaNet),
}

/// One decoder layer over hyper-connected streams: its PLE layer when it holds one, a token
/// mixer and the routed feed-forward block, each read through its own hyper-connection.
pub struct DecoderLayer {
    ple: Option<(PleLayer, usize)>,
    attn_hyper_connection: HyperConnection,
    mixer: Mixer,
    mlp_hyper_connection: HyperConnection,
    mlp: SparseMoe,
    /// The layer's place among the layers of its mixer: its layer of the contexts it reads.
    ordinal: usize,
    /// The residual streams.
    streams: usize,
}

impl DecoderLayer {
    /// The layer at `weights` (`<stack>.layers.<index>`), mixing with `kind`, the `ordinal`-th
    /// layer of that kind, with the PLE layer of dense id `ple` when it holds one, at the rank
    /// `mesh` places. `block` names its routed block among the model's routed layers, or is
    /// empty for a layer outside the decoder stack.
    pub fn new(
        config: &TextConfig,
        weights: Weights<'_>,
        mesh: &DeviceMesh,
        (kind, ordinal, ple): (LayerType, usize, Option<usize>),
        block: String,
    ) -> Result<Self> {
        let eps = config.rms_norm_eps;
        let shape = (config.hidden_size, config.hc_count, config.hc_lowrank);

        let mixer = match kind {
            LayerType::FullAttention => {
                Mixer::Attention(Attention::new(config, weights.at("self_attn"), mesh)?)
            }
            LayerType::LinearAttention => Mixer::Linear(GatedDeltaNet::new(
                config.gated_delta(),
                weights.at("linear_attn"),
                mesh,
            )?),
        };
        let ple = match ple {
            Some(id) => Some((PleLayer::new(config, weights.at("ple"), mesh.tensor)?, id)),
            None => None,
        };

        Ok(Self {
            ple,
            attn_hyper_connection: HyperConnection::new(
                weights.at("attn_hyper_connection"),
                shape,
                eps,
                true,
            )?,
            mixer,
            mlp_hyper_connection: HyperConnection::new(
                weights.at("mlp_hyper_connection"),
                shape,
                eps,
                true,
            )?,
            mlp: sparse_moe(config, weights.at("mlp"), mesh, block)?,
            ordinal,
            streams: config.hc_count,
        })
    }

    /// Whether the layer holds a PLE layer.
    pub fn has_ple(&self) -> bool {
        self.ple.is_some()
    }

    /// The layer over `streams`, `[tokens, C · H]`, the streams the block before read, with
    /// that block's output and combine logits `pending` on them (`None` for a stack's first
    /// layer): `(streams, output, logits)`, the streams its feed-forward block read, the block's
    /// output, `[tokens, H]`, not yet folded into them, and the logits it is folded by.
    ///
    /// `rope` is the step's `(cos, sin)` factors of `coordinates` under `rotary`, `columns` its
    /// per-token columns and `context` each token's n-gram context, which a layer with a PLE
    /// layer reads.
    #[expect(
        clippy::too_many_arguments,
        reason = "the tensors a decoder layer reads and the contexts it writes"
    )]
    pub fn forward(
        &self,
        streams: Tensor,
        pending: Option<(Tensor, Tensor)>,
        rope: (&Tensor, &Tensor),
        rotary: &Rotary,
        coordinates: &Tensor,
        columns: &Columns,
        context: Option<&Tensor>,
        state: &mut Qwen4ExpState,
    ) -> Result<(Tensor, Tensor, Tensor)> {
        // A PLE layer reads the streams themselves, so what is pending on them is folded first.
        let (streams, pending) = match &self.ple {
            None => (streams, pending),
            Some((ple, id)) => {
                let folded = match pending {
                    Some((output, logits)) => {
                        HyperConnection::combine(&streams, &output, &logits, self.streams)?
                    }
                    None => streams,
                };
                let context =
                    context.ok_or_else(|| Error::new("a PLE layer reads an n-gram context"))?;
                let added = ple.forward(&folded, context, &mut state.ple, *id)?;

                let sum = folded
                    .to_dtype(DType::F32)?
                    .broadcast_add(&added.to_dtype(DType::F32)?)?
                    .to_dtype(folded.dtype())?;
                (sum, None)
            }
        };

        let (streams, input, logits) = self.attn_hyper_connection.forward(streams, pending)?;
        let logits = logits.ok_or_else(|| Error::new("a block's read states combine logits"))?;

        let mixed = match &self.mixer {
            Mixer::Linear(network) => network.forward(&input, &mut state.gdn, self.ordinal)?,
            Mixer::Attention(attention) => attention.forward(
                &input,
                rope,
                rotary,
                coordinates,
                columns,
                &mut state.kv,
                &mut state.ring,
                self.ordinal,
            )?,
        };
        drop(input);

        let (streams, input, logits) = self
            .mlp_hyper_connection
            .forward(streams, Some((mixed, logits)))?;
        let logits = logits.ok_or_else(|| Error::new("a block's read states combine logits"))?;

        let output = self.mlp.forward(&input)?;
        Ok((streams, output, logits))
    }
}

/// A layer's routed experts and its shared expert at `weights` (`<layer>.mlp`), at the rank
/// `mesh` places: the experts one module an expert, the shared expert's gate and up projections
/// apart.
///
/// The rank holds the expert axis's window of the block's slots ([`DeviceMesh::experts`]), each
/// slot the expert the deployment's order places there, and its block of each expert's width
/// ([`DeviceMesh::expert_tensor`]); the shared expert is split as a dense layer is, over the
/// whole tensor group.
fn sparse_moe(
    config: &TextConfig,
    weights: Weights<'_>,
    mesh: &DeviceMesh,
    block: String,
) -> Result<SparseMoe> {
    let (experts, intermediate) = (config.num_experts, config.moe_intermediate_size);
    let width = mesh.expert_tensor();
    if !experts.is_multiple_of(mesh.experts.parts as usize)
        || !intermediate.is_multiple_of(width.parts as usize)
    {
        return Err(Error::new(format!(
            "{experts} experts of {intermediate} columns over {} expert and {} tensor ranks",
            mesh.experts.parts, width.parts
        )));
    }

    let stacks = weights.at("experts").experts(
        ["up_proj", "gate_proj", "down_proj"],
        (experts, &block),
        mesh.experts.range(experts),
        width.range(intermediate),
    )?;
    let routing = Routing {
        experts,
        top: config.num_experts_per_tok,
        // The router's weights are the softmax over the selected logits.
        renormalize: true,
        block,
    };
    let shared = match mesh.tensor.parts {
        1 => Parallel::None,
        _ => Parallel::Column(mesh.tensor),
    };

    Ok(SparseMoe::new(
        Moe::new(
            Linear::new(weights.at("gate"), Parallel::None)?,
            stacks,
            routing,
            mesh,
        ),
        Mlp::new(weights.at("shared_expert"), shared)?,
        Linear::new(weights.at("shared_expert_gate"), Parallel::None)?,
    ))
}

/// Qwen3.8 Flash Next's language model on one rank.
pub struct Qwen4Exp {
    config: TextConfig,
    embed_tokens: Embedding,
    layers: Vec<DecoderLayer>,
    /// The read-out of the streams: its norm and mix, without combine logits.
    hyper_connection_mixer: HyperConnection,
    lm_head: Head,
    /// The sectioned rotation of every step, over the time, row and column coordinates.
    rotary: Rotary,
    /// Bytes of each context.
    bytes: [usize; 4],
}

impl Qwen4Exp {
    /// The checkpoint's language model configuration.
    pub fn config(&self) -> &TextConfig {
        &self.config
    }

    /// The model's embedding table, which a drafter reads too.
    pub fn embedding(&self) -> &Embedding {
        &self.embed_tokens
    }

    /// The model's head, which a drafter projects with too.
    pub fn head(&self) -> &Head {
        &self.lm_head
    }

    /// The step's rotary coordinates, `[axes, tokens]` I32: `positions` when a step of image
    /// tokens states them, and each token's position on every axis otherwise.
    pub fn coordinates(&self, positions: &Tensor) -> Result<Tensor> {
        if positions.shape().len() == 2 {
            return positions.reshape(&positions.shape());
        }
        let axes = self.config.rope_parameters.mrope_section.len();
        let tokens = positions.len();
        let row = positions.reshape(&[1, tokens])?;

        Tensor::concat(&vec![&row; axes], 0)
    }

    /// The rotation of the step.
    pub fn rotary(&self) -> &Rotary {
        &self.rotary
    }

    /// The decoder stack over the step's embeddings `hidden`, `[tokens, H]`, which every stream
    /// opens as: the streams after the last layer's output is folded in, `[tokens, C · H]`.
    pub fn decode(
        &self,
        hidden: Tensor,
        (ids, offsets, positions): (&Tensor, &Tensor, &Tensor),
        state: &mut Qwen4ExpState,
    ) -> Result<Tensor> {
        let tokens = hidden.len();
        let streams = self.config.hc_count;

        let coordinates = self.coordinates(positions)?;
        let (cos, sin) = self.rotary.forward(&coordinates)?;
        // An appended context's past half is each entry's length, an overwritten context's each
        // entry's request slot.
        let columns = Columns::new(offsets, state.kv.split().0, state.gdn.split().0, tokens)?;
        let context = match self.layers.iter().any(DecoderLayer::has_ple) {
            true => {
                let mut before = Tensor::unbound();
                call::<TokenHistory>(TokenHistoryArgs {
                    width: self.config.history(),
                    fill: self.config.eos_token_id as usize,
                    out: &mut before,
                })?;
                Some(ngram_context(ids, &before, &columns)?)
            }
            false => None,
        };

        let mut residual = Tensor::concat(&vec![&hidden; streams], 1)?;
        drop(hidden);
        let mut pending: Option<(Tensor, Tensor)> = None;
        for layer in &self.layers {
            let (folded, output, logits) = layer.forward(
                residual,
                pending.take(),
                (&cos, &sin),
                &self.rotary,
                &coordinates,
                &columns,
                context.as_ref(),
                state,
            )?;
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
    type State = Qwen4ExpState;

    fn open(checkpoint: &Checkpoint, mesh: &DeviceMesh) -> Result<Self> {
        let config: Config = checkpoint.config()?;
        let text = config.text_config;
        let weights = checkpoint.weights().at("model").at("language_model");
        if text.layer_types.len() != text.num_hidden_layers {
            return Err(Error::new(format!(
                "{} layer types for {} layers",
                text.layer_types.len(),
                text.num_hidden_layers
            )));
        }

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
        let mut ordinals = [0usize; 2];
        let layers = text
            .layer_types
            .iter()
            .enumerate()
            .map(|(index, &kind)| {
                let ordinal = &mut ordinals[kind as usize];
                let layer = DecoderLayer::new(
                    &text,
                    weights.at("layers").at(index),
                    mesh,
                    (kind, *ordinal, text.ple(index)),
                    format!("layers.{index}.mlp.experts"),
                );
                *ordinal += 1;
                layer
            })
            .collect::<Result<Vec<_>>>()?;
        let embed_tokens =
            Embedding::vocab_parallel(weights.at("embed_tokens"), text.vocab_size, mesh.tensor)?;
        let element = embed_tokens.dtype().size();
        let rope = &text.rope_parameters;
        // The key/value heads a rank holds: its share, or the one head its consecutive ranks
        // share when the split exceeds them. The gated delta layers' state is the rank's share
        // of their heads; the PLE windows and the rings are every rank's whole.
        let kv_heads =
            text.num_key_value_heads / mesh.tensor.over(text.num_key_value_heads)?.parts as usize;
        let parts = mesh.tensor.parts as usize;

        Ok(Self {
            hyper_connection_mixer: HyperConnection::new(
                weights.at("hyper_connection_mixer"),
                (text.hidden_size, text.hc_count, text.hc_lowrank),
                text.rms_norm_eps,
                false,
            )?,
            lm_head: Head::vocab_parallel(
                checkpoint.weights().at("lm_head"),
                text.vocab_size,
                mesh.tensor,
            )?,
            rotary: Rotary::interleaved(rope.rope_theta, text.rotary_dim(), &rope.mrope_section)?,
            bytes: [
                text.attention_bytes(kv_heads, element),
                text.gated_delta_bytes(parts, element),
                text.ple_bytes(element),
                text.ring_bytes(element),
            ],
            embed_tokens,
            layers,
            config: text,
        })
    }

    fn state(&self) -> Qwen4ExpState {
        let [kv, gdn, ple, ring] = self.bytes;

        Qwen4ExpState {
            kv: Context::append(kv),
            gdn: Context::overwrite(gdn),
            ple: Context::overwrite(ple),
            ring: Context::overwrite(ring),
        }
    }

    fn next(&self, request: &Request) -> Option<Call> {
        // The tokens not yet computed: the rest of the prompt, or the token just sampled.
        match request.pending() {
            0 => None,
            tokens => Some(Call::new("forward", tokens)),
        }
    }

    fn forward(&self, batch: &mut Batch<Qwen4ExpState>) -> Result<Outputs> {
        let hidden = self.embed_tokens.forward(batch.ids)?;
        let streams = self.decode(
            hidden,
            (batch.ids, batch.offsets, batch.positions),
            batch.state,
        )?;

        // The read-out is row-wise, so it runs on the rows whose tokens are chosen.
        let rows = streams.take(batch.logits, 0)?;
        let logits = self.compute_logits(&rows)?;
        drop(rows);
        let tokens = sample(&logits, batch.sampling)?;

        Ok(Outputs::tokens(tokens).hidden(streams))
    }

    /// The logits of `rows`, rows of the streams `[rows, C · H]` the forward returns, normalized
    /// and mixed by the read-out first.
    fn compute_logits(&self, rows: &Tensor) -> Result<Tensor> {
        let mixer = &self.hyper_connection_mixer;
        let (mixed, _) = mixer.mix(&mixer.norm(rows)?)?;

        self.lm_head.project(&mixed)
    }
}

//! The model: open, declare, next, forward.

use layers::nn::{
    Attention, Embedding, Head, Heads, Linear, Mlp, Moe, Pipeline, RmsNorm, Rotary, Routing,
    sample, ulysses,
};
use layers::prelude::*;

use crate::config::Config;

/// What one request keeps on the device.
#[derive(State)]
pub struct Qwen3State {
    /// Every layer's keys and values: one position a token, never changed once written.
    pub kv: Context,
}

/// What a decoder layer feeds its tokens forward through.
enum FeedForward {
    /// The gated MLP.
    Dense(Mlp),
    /// Routed experts (`Qwen3MoeSparseMoeBlock`).
    Routed(Moe),
}

impl FeedForward {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        match self {
            Self::Dense(mlp) => mlp.forward(x),
            Self::Routed(experts) => experts.forward(x),
        }
    }
}

/// One decoder layer.
struct DecoderLayer {
    input_layernorm: RmsNorm,
    self_attn: Attention,
    post_attention_layernorm: RmsNorm,
    mlp: FeedForward,
}

impl DecoderLayer {
    fn new(config: &Config, weights: Weights<'_>, mesh: &DeviceMesh, layer: usize) -> Result<Self> {
        let parallel = match mesh.tensor.parts {
            1 => Parallel::None,
            _ => Parallel::Column(mesh.tensor),
        };
        let heads = Heads {
            heads: config.num_attention_heads,
            kv_heads: config.num_key_value_heads,
            head_dim: config.head_dim,
            max_kv_len: config.max_position_embeddings,
        };
        // A member of a sequence split attends its share of the heads of every row.
        let self_attn = match mesh.sequence.parts {
            1 => Attention::new(
                weights.at("self_attn"),
                config.hidden_size,
                heads,
                parallel,
                config.rms_norm_eps,
            )?,
            _ => Attention::sequence(
                weights.at("self_attn"),
                config.hidden_size,
                heads,
                config.rms_norm_eps,
                mesh,
            )?,
        };

        Ok(Self {
            input_layernorm: RmsNorm::new(
                weights.at("input_layernorm"),
                config.hidden_size,
                config.rms_norm_eps,
            )?,
            self_attn,
            post_attention_layernorm: RmsNorm::new(
                weights.at("post_attention_layernorm"),
                config.hidden_size,
                config.rms_norm_eps,
            )?,
            mlp: match config.routes(layer) {
                true => FeedForward::Routed(experts(config, weights.at("mlp"), mesh, layer)?),
                false => FeedForward::Dense(Mlp::new(
                    weights.at("mlp"),
                    config.hidden_size,
                    config.intermediate_size,
                    parallel,
                )?),
            },
        })
    }
}

/// The routed experts of decoder layer `layer` at `weights` (`<layer>.mlp`), at the rank `mesh`
/// places. The checkpoint stores one module an expert (`experts.<e>.{gate,up,down}_proj`), dense
/// or in a packed representation its export declares: the rank holds the expert axis's window of
/// the block's slots, each the expert the deployment's order places there, and its block of each
/// expert's intermediate width ([`DeviceMesh::expert_tensor`]), read as the grouped products'
/// stacks in the representation the checkpoint stores them in (`Weights::experts`).
fn experts(config: &Config, weights: Weights<'_>, mesh: &DeviceMesh, layer: usize) -> Result<Moe> {
    let (experts, intermediate) = (config.num_experts, config.moe_intermediate_size);
    if experts % mesh.experts.parts as usize != 0 {
        return Err(Error::new(format!(
            "{experts} experts over {} expert ranks",
            mesh.experts.parts
        )));
    }
    // Each expert's block of the intermediate width: whole when the expert axis divides the
    // experts over the tensor group.
    let width = mesh.expert_tensor();
    if intermediate % width.parts as usize != 0 {
        return Err(Error::new(format!(
            "experts of {intermediate} columns over {} tensor ranks",
            width.parts
        )));
    }

    let routing = Routing {
        experts,
        top: config.num_experts_per_tok,
        renormalize: config.norm_topk_prob,
        block: format!("layers.{layer}.mlp.experts"),
    };
    let stacks = weights.at("experts").experts(
        ["up_proj", "gate_proj", "down_proj"],
        (experts, &routing.block),
        mesh.experts.range(experts),
        width.range(intermediate),
        config.hidden_size,
    )?;

    Ok(Moe::new(
        Linear::new(weights.at("gate"), config.hidden_size, experts, Parallel::None)?,
        stacks,
        routing,
        mesh,
    ))
}

/// Qwen3 on one rank.
pub struct Qwen3 {
    embed_tokens: Embedding,
    /// The decoder layers of this rank's pipeline stage, in order.
    layers: Vec<DecoderLayer>,
    pipeline: Pipeline,
    norm: RmsNorm,
    lm_head: Head,
    rotary: Rotary,
    kv_bytes: usize,
    /// The sequence split this rank's member holds its share of a batch's rows of.
    sequence: Split,
}

impl Model for Qwen3 {
    type State = Qwen3State;

    fn open(checkpoint: &Checkpoint, mesh: &DeviceMesh) -> Result<Self> {
        let config: Config = checkpoint.config()?;
        let dtype = config.dtype();
        let weights = checkpoint.weights(dtype).at("model");

        // A forward runs over one group: at most one of the tensor, pipeline and sequence axes
        // splits the model.
        let splits = [mesh.tensor, mesh.pipeline, mesh.sequence];
        if splits.iter().filter(|split| split.parts > 1).count() > 1 {
            return Err(Error::new(format!(
                "tensor, pipeline and sequence splits {splits:?}: one of them splits the model"
            )));
        }

        // Every layer attends: a stage of a pipeline holds its share of them.
        let pipeline = Pipeline::new(mesh.pipeline);
        let held = pipeline.layers(config.num_hidden_layers, |_| true)?;
        let layers = held
            .clone()
            .map(|index| DecoderLayer::new(&config, weights.at("layers").at(index), mesh, index))
            .collect::<Result<Vec<_>>>()?;
        let embed_tokens = Embedding::vocab_parallel(
            weights.at("embed_tokens"),
            config.vocab_size,
            config.hidden_size,
            mesh.tensor,
        )?;

        // A tied head reads the embedding table.
        let head = match config.tie_word_embeddings {
            true => weights.at("embed_tokens"),
            false => checkpoint.weights(dtype).at("lm_head"),
        };
        let kv_heads =
            config.num_key_value_heads / (mesh.tensor.parts * mesh.sequence.parts) as usize;

        Ok(Self {
            lm_head: Head::vocab_parallel(head, config.hidden_size, config.vocab_size, mesh.tensor)?,
            norm: RmsNorm::new(weights.at("norm"), config.hidden_size, config.rms_norm_eps)?,
            rotary: Rotary::new(config.rope_theta().map_err(Error::new)?, config.head_dim)?,
            kv_bytes: config.kv_bytes(held.len(), kv_heads, embed_tokens.dtype().size()),
            embed_tokens,
            layers,
            pipeline,
            sequence: mesh.sequence,
        })
    }

    fn state(&self) -> Qwen3State {
        Qwen3State {
            kv: Context::append(self.kv_bytes),
        }
    }

    fn next(&self, request: &Request) -> Option<Call> {
        // The tokens not yet computed: the rest of the prompt, or the token just sampled.
        match request.pending() {
            0 => None,
            tokens => Some(Call::new("forward", tokens)),
        }
    }

    fn forward(&self, batch: &mut Batch<Qwen3State>) -> Result<Outputs> {
        // The first layer of the stack normalizes the embeddings alone, which open the residual
        // stream; every later norm adds the previous layer's output into the stream first. A
        // later stage of a pipeline starts from the rows the stage before it left.
        let embedded = self.embed_tokens.forward(batch.ids)?;
        let (mut hidden, mut residual) = self.pipeline.input(embedded)?;

        // Every layer turns its queries and keys by the factors of the batch's positions: a
        // member of a sequence split turns every row of its heads.
        let (cos, sin) = self.rotary.forward(batch.positions)?;

        // A member of a sequence split computes its layers over its share of the rows.
        let tokens = hidden.len();
        if self.sequence.parts > 1 {
            hidden = ulysses::share(&hidden, self.sequence)?;
        }

        for (index, layer) in self.layers.iter().enumerate() {
            let normalized = match residual.as_mut() {
                None => {
                    let normalized = layer.input_layernorm.forward(&hidden)?;
                    residual = Some(hidden);
                    normalized
                }
                Some(stream) => layer.input_layernorm.add(&hidden, stream)?,
            };
            let stream = residual
                .as_mut()
                .ok_or_else(|| Error::new("the residual stream opens at the first layer"))?;

            let mixed =
                layer
                    .self_attn
                    .forward(&normalized, (&cos, &sin), &mut batch.state.kv, index)?;
            drop(normalized);

            let normalized = layer.post_attention_layernorm.add(&mixed, stream)?;
            drop(mixed);
            hidden = layer.mlp.forward(&normalized)?;
        }

        let stream = residual.ok_or_else(|| Error::new("a decoder stack of no layers"))?;
        let mut normalized = self.pipeline.output(hidden, stream, &self.norm)?;
        if self.sequence.parts > 1 {
            normalized = ulysses::gather(&normalized, self.sequence, tokens)?;
        }

        let logits = self.lm_head.forward(&normalized, batch.logits)?;
        let tokens = sample(&logits, batch.sampling)?;

        Ok(Outputs::tokens(tokens).hidden(normalized))
    }

    /// The head's logits of normalized hidden rows, as the forward projects its chosen rows.
    fn compute_logits(&self, hidden: &Tensor) -> Result<Tensor> {
        self.lm_head.project(hidden)
    }
}

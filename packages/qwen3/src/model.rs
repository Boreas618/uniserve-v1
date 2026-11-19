//! The model: open, declare, next, forward.

use uniserve::nn::{
    Attention, Embedding, Head, Heads, Linear, Mlp, Moe, Pipeline, RmsNorm, Rotary, Routing,
    sample, ulysses,
};
use uniserve::prelude::*;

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
                parallel,
                heads.split(mesh.tensor)?,
                config.rms_norm_eps,
            )?,
            _ => Attention::sequence(weights.at("self_attn"), heads, config.rms_norm_eps, mesh)?,
        };

        Ok(Self {
            input_layernorm: RmsNorm::new(weights.at("input_layernorm"), config.rms_norm_eps)?,
            self_attn,
            post_attention_layernorm: RmsNorm::new(
                weights.at("post_attention_layernorm"),
                config.rms_norm_eps,
            )?,
            mlp: match config.routes(layer) {
                true => FeedForward::Routed(experts(config, weights.at("mlp"), mesh, layer)?),
                false => FeedForward::Dense(Mlp::new(weights.at("mlp"), parallel)?),
            },
        })
    }
}

/// The routed experts of decoder layer `layer` at `weights` (`<layer>.mlp`), at the rank `mesh`
/// places. The checkpoint stores one module an expert (`experts.<e>.{gate,up,down}_proj`): the
/// rank reads its window of the experts' up rows, then their gate rows, as one stack, and their
/// down projections as another, each its block of the intermediate width
/// ([`DeviceMesh::expert_tensor`]).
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
    let columns = [width.range(intermediate)];
    let list = weights.at("experts");

    let routing = Routing {
        experts,
        top: config.num_experts_per_tok,
        renormalize: config.norm_topk_prob,
        block: format!("layers.{layer}.mlp.experts"),
    };
    let held = routing.held(mesh)?;
    let mut up_gate = Vec::with_capacity(2 * held.len());
    let mut down = Vec::with_capacity(held.len());
    for &expert in &held {
        let module = list.at(expert);
        up_gate.push(module.at("up_proj").at("weight"));
        up_gate.push(module.at("gate_proj").at("weight"));
        down.push(module.at("down_proj").at("weight"));
    }
    let by_rows = [(0, &columns[..])];
    let by_columns = [(1, &columns[..])];
    let up_gate: Vec<_> = up_gate
        .into_iter()
        .map(|weights| (weights, &by_rows[..]))
        .collect();
    let down: Vec<_> = down
        .into_iter()
        .map(|weights| (weights, &by_columns[..]))
        .collect();

    // The concatenations are `[held · 2 · intermediate, hidden]` and `[held · hidden,
    // intermediate]`: viewed as one matrix an expert.
    let (held, block) = (held.len(), columns[0].len());
    let up_gate = Weights::concat(&up_gate)?.reshape(&[held, 2 * block, config.hidden_size])?;
    let down = Weights::concat(&down)?.reshape(&[held, config.hidden_size, block])?;

    Ok(Moe::new(
        Linear::new(weights.at("gate"), Parallel::None)?,
        (up_gate, down),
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
        let weights = checkpoint.weights().at("model");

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
        let embed_tokens =
            Embedding::vocab_parallel(weights.at("embed_tokens"), config.vocab_size, mesh.tensor)?;

        // A tied head reads the embedding table.
        let head = match config.tie_word_embeddings {
            true => weights.at("embed_tokens"),
            false => checkpoint.weights().at("lm_head"),
        };
        let kv_heads =
            config.num_key_value_heads / (mesh.tensor.parts * mesh.sequence.parts) as usize;

        Ok(Self {
            lm_head: Head::vocab_parallel(head, config.vocab_size, mesh.tensor)?,
            norm: RmsNorm::new(weights.at("norm"), config.rms_norm_eps)?,
            rotary: Rotary::new(config.rope_theta, config.head_dim)?,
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
}

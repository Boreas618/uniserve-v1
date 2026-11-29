//! The model: open, declare, next, forward.

use layers::nn::{
    Attention, Embedding, Head, Heads, Linear, Mlp, Moe, Partial, Pipeline, RmsNorm, Rotary,
    Routing, attention_context, sample, ulysses,
};
use layers::prelude::*;

use crate::config::Config;

/// What one request keeps on the device.
#[derive(Contexts)]
pub struct Qwen3State {
    /// Every layer's keys and values: one position a token, never changed once written.
    pub kv: Context,
}

/// What a decoder layer feeds its tokens forward through.
enum FeedForward {
    /// The gated MLP.
    Dense(Mlp),
    /// Routed experts (`Qwen3MoeSparseMoeBlock`) and their router; the experts are boxed so a
    /// dense layer's value is not the size of a routed one's.
    Routed(Box<Moe>, Linear),
}

impl FeedForward {
    /// This rank's addend of the block's output over `x`.
    fn forward(&self, x: &Tensor) -> Result<Partial> {
        match self {
            Self::Dense(mlp) => mlp.forward(x),
            Self::Routed(experts, router) => experts.forward(x, &router.forward(x)?),
        }
    }
}

/// The attention heads of every layer of the model `config` states, whole.
fn heads(config: &Config) -> Heads {
    Heads {
        heads: config.num_attention_heads,
        kv_heads: config.num_key_value_heads,
        head_dim: config.head_dim,
        max_kv_len: config.max_position_embeddings,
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
        let heads = heads(config);
        // A member of a sequence split attends its share of the heads of every row.
        let self_attn = match mesh.sequence.parts {
            1 => Attention::new(
                weights.at("self_attn"),
                &config.quantization,
                config.hidden_size,
                heads,
                parallel,
                config.rms_norm_eps,
            )?,
            _ => Attention::sequence(
                weights.at("self_attn"),
                &config.quantization,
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
                true => FeedForward::Routed(
                    Box::new(experts(config, weights.at("mlp"), mesh, layer)?),
                    Linear::new(
                        weights.at("mlp").at("gate"),
                        &config.quantization,
                        config.hidden_size,
                        config.num_experts,
                        Parallel::None,
                    )?,
                ),
                false => FeedForward::Dense(Mlp::new(
                    weights.at("mlp"),
                    &config.quantization,
                    config.hidden_size,
                    config.intermediate_size,
                    parallel,
                )?),
            },
        })
    }
}

/// The routed experts of decoder layer `layer` at `weights` (`<layer>.mlp`), at the rank `mesh`
/// places. The checkpoint stores one module an expert (`experts.<e>.{gate,up,down}_proj`): the
/// rank holds the expert axis's window of the block's slots, each the expert the deployment's
/// order places there, and its block of each expert's intermediate width
/// ([`DeviceMesh::expert_tensor`]), read as the routed product's stacks (`Held::modules`).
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
        hidden: config.hidden_size,
        block: format!("layers.{layer}.mlp.experts"),
    };
    let columns = width.range(intermediate);
    let held = routing.held(mesh, columns.len())?;
    let stacks = held.modules(
        &weights.at("experts"),
        &config.quantization,
        (experts, config.hidden_size),
        &columns,
    )?;

    Moe::new(stacks, routing, &held, mesh)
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
    /// The attention layers this rank holds, the key/value heads it keeps of each (its slice of
    /// the layer's) and their width.
    kv: (usize, Slice, usize),
    /// The sequence split this rank's member holds its share of a batch's rows of.
    sequence: Split,
}

impl Model for Qwen3 {
    type Contexts = Qwen3State;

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
        // The key/value heads the rank's attention projects under the split its layers divide
        // heads by, the sequence axis's in a Ulysses group, the tensor axis's otherwise
        // (`DecoderLayer::new`): its block of them, or the one head it shares with the ranks
        // that replicate it when the split outnumbers them.
        let heads_split = match mesh.sequence.parts {
            1 => mesh.tensor,
            _ => mesh.sequence,
        };
        let kv_heads = heads(&config).kv_slice(heads_split)?;

        Ok(Self {
            lm_head: Head::vocab_parallel(
                head,
                &config.quantization,
                config.hidden_size,
                config.vocab_size,
                mesh.tensor,
            )?,
            norm: RmsNorm::new(weights.at("norm"), config.hidden_size, config.rms_norm_eps)?,
            rotary: Rotary::new(config.rope_theta().map_err(Error::new)?, config.head_dim)?,
            kv: (held.len(), kv_heads, config.head_dim),
            embed_tokens,
            layers,
            pipeline,
            sequence: mesh.sequence,
        })
    }

    fn contexts(&self) -> Qwen3State {
        Qwen3State {
            kv: {
                let (layers, kv_heads, head_dim) = self.kv;
                attention_context(layers, kv_heads, head_dim, self.embed_tokens.dtype())
            },
        }
    }

    /// The prompt positions no step was issued for, as one prompt step; once every prompt
    /// position is issued, a decode of the token the request continues from. The choice reads
    /// the host's facts only (`unissued`), so it waits for no step in flight.
    fn next(&self, request: &Request) -> Option<Forward> {
        match request.unissued() {
            0 => Some(Forward::new("forward", 1)),
            left => Some(Forward::new("forward", left)),
        }
    }

    fn forward(&self, batch: &mut Batch<Qwen3State>) -> Result<Outputs> {
        // The first layer of the stack normalizes the embeddings alone, which open the residual
        // stream; every later norm adds the previous layer's output into the stream first. A
        // later stage of a pipeline starts from the rows the stage before it left.
        let embedded = self.embed_tokens.forward(batch.ids)?;
        let (mut embedded, mut residual) = self.pipeline.input(embedded)?;

        // Every layer turns its queries and keys by the factors of the batch's positions: a
        // member of a sequence split turns every row of its heads.
        let (cos, sin) = self.rotary.forward(batch.positions)?;

        // A member of a sequence split computes its layers over its share of the rows.
        let tokens = embedded.len();
        if self.sequence.parts > 1 {
            embedded = ulysses::share(&embedded, self.sequence)?;
        }

        let mut hidden = Partial::from(embedded);
        for (index, layer) in self.layers.iter().enumerate() {
            let normalized = match residual.as_mut() {
                None => {
                    let hidden = hidden.reduce()?;
                    let normalized = layer.input_layernorm.forward(&hidden)?;
                    residual = Some(hidden);
                    normalized
                }
                Some(stream) => layer.input_layernorm.add(hidden, stream)?,
            };
            let stream = residual
                .as_mut()
                .ok_or_else(|| Error::new("the residual stream opens at the first layer"))?;

            let mixed = layer.self_attn.forward(
                &normalized,
                Some((&cos, &sin)),
                &mut batch.contexts.kv,
                index,
            )?;
            drop(normalized);

            let normalized = layer.post_attention_layernorm.add(mixed, stream)?;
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

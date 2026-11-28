//! The model: open, declare, next, forward.

use layers::nn::{
    Attention, Embedding, Head, Heads, Linear, Moe, Rotary, Rotation, Routing, RowLinear, Scoring,
    StackedNames, UngatedMlp, attention_context, sample,
};
use layers::ops::{GatedResidualNorm, GatedResidualNormArgs, activation};
use layers::prelude::*;
use layers::quantization::Quantization;

use crate::config::Config;

/// What one request keeps on the device.
#[derive(Contexts)]
pub struct ErgoState {
    /// The sliding-window layers' keys and values: the last positions of their window.
    pub local: Context,
    /// The global layers' keys and values: every position of the request.
    pub global: Context,
}

/// One norm's FP32 weight, `[width]`, at `weights` (its module).
fn norm_weight(weights: Weights<'_>, width: usize) -> Result<Tensor> {
    weights
        .at("weight")
        .with_dtype(DType::F32)
        .tensor(&[width], Parallel::None)
}

/// The FP32 vector stored at `weights` (the tensor itself), `[width]`: a residual gate's or an
/// output norm's `scale`.
fn vector(weights: Weights<'_>, width: usize) -> Result<Tensor> {
    weights
        .with_dtype(DType::F32)
        .tensor(&[width], Parallel::None)
}

/// A sublayer's boundary weights: the post-norm of its output and its residual gate.
struct Boundary {
    post: Tensor,
    gate: Tensor,
}

impl Boundary {
    fn new(weights: &Weights<'_>, (post, gate): (&str, &str), width: usize) -> Result<Self> {
        Ok(Self {
            post: norm_weight(weights.at(post), width)?,
            gate: vector(weights.at(gate).at("scale"), width)?,
        })
    }
}

/// A routed layer's feed-forward: the shared expert, its output norm, the router and the
/// routed experts.
struct Routed {
    shared: UngatedMlp,
    /// `[hidden]` F32: the shared expert's output norm.
    shared_norm: Tensor,
    /// The router, `[hidden, experts]` as stored, its scores in FP32.
    router: Linear,
    experts: Moe,
}

/// What a layer feeds its tokens forward through.
enum FeedForward {
    /// The leading layers' dense ReLU² network.
    Dense(Box<UngatedMlp>),
    /// Routed experts beside a shared expert.
    Routed(Box<Routed>),
}

/// One decoder layer.
struct DecoderLayer {
    /// `[hidden]` F32: the attention's input norm.
    attention_norm: Tensor,
    attention: Attention,
    /// Whether the layer attends a sliding window (its keys in the `local` context).
    local: bool,
    /// The layer's index among its context's layers.
    slot: usize,
    attended: Boundary,
    /// `[hidden]` F32: the feed-forward's input norm.
    ffn_norm: Tensor,
    feed_forward: FeedForward,
    fed: Boundary,
}

/// The routed experts of layer `layer` at `weights` (its `feed_forward`), held at the rank
/// `mesh` places: whole experts of the expert axis's window of the block's slots, as an
/// expert-parallel tensor group or a rank of no split holds them; each route's output
/// normalized by its expert's own norm before the routes' sum.
fn experts(config: &Config, weights: &Weights<'_>, mesh: &DeviceMesh, layer: usize) -> Result<Moe> {
    let (hidden, width) = (config.hidden_size, config.moe_intermediate_size);
    let routing = Routing {
        experts: config.num_experts,
        top: config.num_experts_per_tok,
        renormalize: true,
        hidden,
        block: format!("layers.{layer}.feed_forward"),
    };
    let columns = mesh.expert_tensor().range(width);
    let held = routing.held(mesh, columns.len())?;
    let stacks = held.stacked_mxfp4(
        weights,
        StackedNames {
            up: ("up_proj", "up_proj_scale"),
            down: ("down_proj", "down_proj_scale"),
        },
        (hidden, width),
        &columns,
        activation::RELU2,
    )?;

    // Each held expert's row of the block's `[experts, hidden]` output norms, in slot order.
    let table = weights
        .at("expert_output_norm")
        .at("scale")
        .with_dtype(DType::F32);
    let norms = held.rows(&table, hidden)?;
    let bias = vector(weights.at("router_bias"), config.num_experts)?;

    Moe::new(stacks, routing, &held, mesh)?
        .scoring(Scoring::Sigmoid {
            bias,
            scale: config.moe_routed_scaling_factor,
            rounded: true,
        })
        .activation(activation::RELU2)
        .normed(norms, config.rms_norm_eps, mesh)
}

impl DecoderLayer {
    fn new(
        config: &Config,
        weights: Weights<'_>,
        mesh: &DeviceMesh,
        (layer, slot): (usize, usize),
    ) -> Result<Self> {
        let hidden = config.hidden_size;
        let tensor = mesh.tensor;
        let parallel = match tensor.parts {
            1 => Parallel::None,
            _ => Parallel::Column(tensor),
        };
        let heads = Heads {
            heads: config.num_attention_heads,
            kv_heads: config.num_key_value_heads,
            head_dim: config.head_dim,
            max_kv_len: config.max_position_embeddings,
        };
        let local = config.is_local(layer);
        let attention = Attention::fused(
            weights.at("attention"),
            ("wqkv", "wo"),
            &Quantization::DENSE,
            hidden,
            heads,
            parallel,
            config.rms_norm_eps,
        )?;
        let attention = match local {
            true => attention
                .rotation(Rotation::Pairs)
                .window(config.local_attention_window),
            false => attention
                .rotation(Rotation::None)
                .scaled(config.global_attention_scale.unwrap_or(1.0)),
        };

        let ffn = weights.at("feed_forward");
        let feed_forward = match config.routes(layer) {
            false => FeedForward::Dense(Box::new(UngatedMlp::of_modules(
                (ffn.at("up"), ffn.at("down")),
                &Quantization::DENSE,
                (hidden, config.first_dense_intermediate_size),
                parallel,
            )?)),
            true => {
                let shared = config.shared_intermediate_size;
                FeedForward::Routed(Box::new(Routed {
                    shared: UngatedMlp::new((
                        Linear::transposed(ffn.at("shared_up_proj"), hidden, shared, parallel)?,
                        RowLinear::transposed(ffn.at("shared_down_proj"), shared, hidden, tensor)?,
                    )),
                    shared_norm: vector(ffn.at("shared_expert_output_norm").at("scale"), hidden)?,
                    router: Linear::transposed(
                        ffn.at("gate_kernel"),
                        hidden,
                        config.num_experts,
                        Parallel::None,
                    )?,
                    experts: experts(config, &ffn, mesh, layer)?,
                }))
            }
        };

        Ok(Self {
            attention_norm: norm_weight(weights.at("attention_norm"), hidden)?,
            attention,
            local,
            slot,
            attended: Boundary::new(
                &weights,
                ("post_attention_norm", "post_attention_residual"),
                hidden,
            )?,
            ffn_norm: norm_weight(weights.at("ffn_norm"), hidden)?,
            feed_forward,
            fed: Boundary::new(&weights, ("post_ffn_norm", "post_ffn_residual"), hidden)?,
        })
    }
}

/// One sublayer boundary over the FP32 `residual` ([`GatedResidualNorm`]): with `branch`, the
/// sublayer's reduced BF16 output (and `shared`, the shared expert's before its norm), its
/// post-norm and gated mix into the residual; then the next projection's BF16 input under
/// `next`'s norm weight.
fn boundary(
    (branch, shared): (Option<&Tensor>, Option<(&Tensor, &Tensor)>),
    weights: Option<&Boundary>,
    residual: &mut Tensor,
    next: &Tensor,
    eps: f32,
) -> Result<Tensor> {
    let unbound = Tensor::unbound();
    let mut input = Tensor::temporary(&[residual.len(), residual.width()], DType::Bf16);
    let (shared, shared_weight) = shared.unwrap_or((&unbound, &unbound));
    call::<GatedResidualNorm>(GatedResidualNormArgs {
        branch: branch.unwrap_or(&unbound),
        shared,
        shared_weight,
        post_weight: weights.map_or(&unbound, |weights| &weights.post),
        gate: weights.map_or(&unbound, |weights| &weights.gate),
        residual,
        next_weight: next,
        eps,
        next: &mut input,
    })?;
    Ok(input)
}

/// Ergo on one rank.
pub struct Ergo {
    embed_tokens: Embedding,
    layers: Vec<DecoderLayer>,
    /// `[hidden]` F32: the final norm.
    norm: Tensor,
    lm_head: Head,
    rotary: Rotary,
    eps: f32,
    /// The rank's slice of each layer's key/value heads, their width, and each context's
    /// layers and the positions its window keeps (zero for every position).
    kv: (Slice, usize, [(usize, usize); 2]),
}

impl Model for Ergo {
    type Contexts = ErgoState;

    fn open(checkpoint: &Checkpoint, mesh: &DeviceMesh) -> Result<Self> {
        let config: Config = checkpoint.config()?;
        config.check().map_err(Error::new)?;
        if mesh.pipeline.parts > 1 || mesh.sequence.parts > 1 {
            return Err(Error::new(
                "Ergo is served by a tensor-parallel group, its experts whole on its ranks or \
                 split by the group: a pipeline or sequence split is not",
            ));
        }
        let weights = checkpoint.weights(DType::Bf16);
        let hidden = config.hidden_size;
        let drafts = checkpoint.drafts();

        let mut counts = [0_usize; 2];
        let layers = (0..config.num_hidden_layers)
            .map(|layer| {
                let class = usize::from(!config.is_local(layer));
                let slot = counts[class];
                counts[class] += 1;
                DecoderLayer::new(&config, weights.at("layers").at(layer), mesh, (layer, slot))
            })
            .collect::<Result<Vec<_>>>()?;

        // A sliding-window layer's context keeps its window behind a step's first query, and a
        // verification's queries reach `drafts` positions past it.
        let window = config.local_attention_window + drafts;
        Ok(Self {
            embed_tokens: Embedding::vocab_parallel(
                weights.at("tok_embeddings").with_dtype(DType::F32),
                config.vocab_size,
                hidden,
                mesh.tensor,
            )?,
            layers,
            norm: norm_weight(weights.at("norm"), hidden)?,
            lm_head: Head::vocab_parallel(
                weights.at("output"),
                &Quantization::DENSE,
                hidden,
                config.vocab_size,
                mesh.tensor,
            )?
            .fp32(),
            rotary: Rotary::new(config.rope_theta, config.head_dim)?,
            eps: config.rms_norm_eps,
            kv: (
                Slice::of(mesh.tensor, config.num_key_value_heads),
                config.head_dim,
                [(counts[0], window), (counts[1], 0)],
            ),
        })
    }

    fn contexts(&self) -> ErgoState {
        let (heads, head_dim, [(local, window), (global, _)]) = self.kv;
        ErgoState {
            local: attention_context(local, heads, head_dim, DType::Bf16).window(window),
            global: attention_context(global, heads, head_dim, DType::Bf16),
        }
    }

    /// The prompt positions no step was issued for, as one prompt step; once every prompt
    /// position is issued, a decode of the token the request continues from.
    fn next(&self, request: &Request) -> Option<Forward> {
        match request.unissued() {
            0 => Some(Forward::new("forward", 1)),
            left => Some(Forward::new("forward", left)),
        }
    }

    fn forward(&self, batch: &mut Batch<ErgoState>) -> Result<Outputs> {
        // The residual stream opens as the FP32 embeddings, and the first layer's attention
        // reads their norm.
        let mut residual = self.embed_tokens.forward(batch.ids)?;
        let first = self
            .layers
            .first()
            .ok_or_else(|| Error::new("a decoder stack of no layers"))?;
        let mut input = boundary(
            (None, None),
            None,
            &mut residual,
            &first.attention_norm,
            self.eps,
        )?;

        // The sliding-window layers turn their queries and keys by adjacent pairs of the
        // batch's positions; the global layers encode no position.
        let (cos, sin) = self.rotary.forward(batch.positions)?;

        for (index, layer) in self.layers.iter().enumerate() {
            let next_norm = match self.layers.get(index + 1) {
                Some(next) => &next.attention_norm,
                None => &self.norm,
            };
            let (rope, context) = match layer.local {
                true => (Some((&cos, &sin)), &mut batch.contexts.local),
                false => (None, &mut batch.contexts.global),
            };

            let attended = layer
                .attention
                .forward(&input, rope, context, layer.slot)?
                .reduce()?;
            input = boundary(
                (Some(&attended), None),
                Some(&layer.attended),
                &mut residual,
                &layer.ffn_norm,
                self.eps,
            )?;
            drop(attended);

            input = match &layer.feed_forward {
                FeedForward::Dense(mlp) => {
                    let fed = mlp.forward(&input)?.reduce()?;
                    boundary(
                        (Some(&fed), None),
                        Some(&layer.fed),
                        &mut residual,
                        next_norm,
                        self.eps,
                    )?
                }
                FeedForward::Routed(routed) => {
                    let shared = routed.shared.forward(&input)?;
                    let scores = routed.router.forward_as(&input, DType::F32)?;
                    let fed = routed.experts.forward(&input, &scores)?.reduce()?;
                    drop(scores);
                    let shared = shared.reduce()?;
                    boundary(
                        (Some(&fed), Some((&shared, &routed.shared_norm))),
                        Some(&layer.fed),
                        &mut residual,
                        next_norm,
                        self.eps,
                    )?
                }
            };
        }
        drop((cos, sin, residual));

        let logits = self.lm_head.forward(&input, batch.logits)?;
        let tokens = sample(&logits, batch.sampling)?;

        Ok(Outputs::tokens(tokens).hidden(input))
    }

    /// The head's FP32 logits of normalized hidden rows, as the forward projects its chosen
    /// rows.
    fn compute_logits(&self, hidden: &Tensor) -> Result<Tensor> {
        self.lm_head.project(hidden)
    }
}

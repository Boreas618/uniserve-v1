//! The model: open, declare, next, forward.

use evoserve::checkpoint::DRAFTER;
use evoserve::progress::Rule;
use layers::nn::dspark::{self, Drafter};
use layers::nn::{
    AR_GRN_STAGING, Attention, Embedding, Head, Heads, Linear, Moe, Partial, Rotary, Rotation,
    Routing, RowLinear, Scoring, StackedNames, UngatedMlp, attention_context, distribution, sample,
    symmetric_staging_or_temp,
};
use layers::ops::{
    Accept, AcceptArgs, AllReduceGatedResidualNorm, AllReduceGatedResidualNormArgs,
    GatedResidualNorm, GatedResidualNormArgs, activation,
};
use layers::prelude::*;
use layers::quantization::Quantization;

use crate::config::Config;

/// The function of a step that verifies a request's drafts and drafts its next ones.
const VERIFY: &str = "verify";

/// The drafter's configuration in the checkpoint the deployment composes it into
/// (`speculative_config.model`, the drafter component).
const DRAFTER_CONFIG: &str = "drafter/config.json";

/// What one request keeps on the device.
pub struct ErgoState {
    /// The sliding-window layers' keys and values: the last positions of their window.
    pub local: Context,
    /// The global layers' keys and values: every position of the request.
    pub global: Context,
    /// The DSpark drafter's keys and values of its context entries and blocks (the draft cache),
    /// declared when the deployment composes the drafter, whether or not it drafts
    /// (`Drafter::context`).
    pub drafter: Option<Context>,
}

impl Contexts for ErgoState {
    fn named(&mut self) -> Vec<(&'static str, &mut Context)> {
        let mut contexts = vec![("local", &mut self.local), ("global", &mut self.global)];
        if let Some(drafter) = &mut self.drafter {
            contexts.push(("drafter", drafter));
        }
        contexts
    }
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

/// A routed layer's feed-forward: fused `[gate_kernel; shared_up_proj]` projection, the shared
/// expert's down projection and output norm, and the routed experts.
struct Routed {
    /// Fused `[hidden, num_experts + local_shared]` transposed (`kxn`) BF16 projection evaluated
    /// in FP32 so `scores` and `shared_mid` come from a single GEMM launch.
    router_and_shared_up: Linear,
    shared_down: RowLinear,
    /// `[hidden]` F32: the shared expert's output norm.
    shared_norm: Tensor,
    num_experts: usize,
    shared_local: usize,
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
                let router = Linear::transposed(
                    ffn.at("gate_kernel"),
                    hidden,
                    config.num_experts,
                    Parallel::None,
                )?;
                let shared_up =
                    Linear::transposed(ffn.at("shared_up_proj"), hidden, shared, parallel)?;
                let router_w = router
                    .transposed_weight()
                    .ok_or_else(|| Error::new("Ergo gate_kernel must be transposed"))?;
                let shared_up_w = shared_up
                    .transposed_weight()
                    .ok_or_else(|| Error::new("Ergo shared_up_proj must be transposed"))?;
                let shared_local = shared_up_w.width();
                let fused = concat(&[router_w, shared_up_w], 1)?;
                drop((router, shared_up));
                FeedForward::Routed(Box::new(Routed {
                    router_and_shared_up: Linear::from_transposed_weight(fused),
                    shared_down: RowLinear::transposed(
                        ffn.at("shared_down_proj"),
                        shared,
                        hidden,
                        tensor,
                    )?,
                    shared_norm: vector(ffn.at("shared_expert_output_norm").at("scale"), hidden)?,
                    num_experts: config.num_experts,
                    shared_local,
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

/// One sublayer boundary consuming a `Partial` `[rows, hidden]` (or `[2 * rows, hidden]`
/// `[branch; shared]` when `shared_weight` is `Some`), fusing the TP all-reduce into
/// [`AllReduceGatedResidualNorm`] whenever `partial` spans a distributed axis. When `captured`
/// is `Some`, writes `bf16_rn(residual)` into that strided slice in the same kernel.
#[allow(clippy::too_many_arguments)]
fn boundary_partial(
    mut partial: Partial,
    shared_weight: Option<&Tensor>,
    weights: &Boundary,
    residual: &mut Tensor,
    next: &Tensor,
    eps: f32,
    captured: Option<&mut Tensor>,
    skip_publish: usize,
) -> Result<Tensor> {
    let unbound = Tensor::unbound();
    if let Some(axis) = partial.over() {
        let mut input = Tensor::temporary(&[residual.len(), residual.width()], DType::Bf16);
        call::<AllReduceGatedResidualNorm>(AllReduceGatedResidualNormArgs {
            axis: axis.code() as usize,
            partial: partial.addend(),
            shared_weight: shared_weight.unwrap_or(&unbound),
            post_weight: &weights.post,
            gate: &weights.gate,
            residual,
            next_weight: next,
            eps,
            next: &mut input,
            captured,
            skip_publish,
        })?;
        return Ok(input);
    }
    let reduced = partial.reduce()?;
    let input = match shared_weight {
        Some(sw) => {
            let rows = residual.len();
            let branch = reduced.narrow(0, 0, rows)?;
            let shared = reduced.narrow(0, rows, rows)?;
            boundary(
                (Some(&branch), Some((&shared, sw))),
                Some(weights),
                residual,
                next,
                eps,
            )?
        }
        None => boundary((Some(&reduced), None), Some(weights), residual, next, eps)?,
    };
    if let Some(cap) = captured {
        let cast = residual.to_dtype(DType::Bf16)?;
        cap.slice_set(&cast, 0, 0)?;
    }
    Ok(input)
}

/// The DSpark drafter of a deployment that drafts, and how its verifications judge the drafts.
struct Speculation {
    drafter: Drafter,
    /// The target layers whose states the drafter reads, ascending: the order the forward
    /// passes them and the drafter's `fc` reads them.
    targets: Vec<usize>,
    /// The rule a verification judges the drafts by, and its rates (`Checkpoint::acceptance`).
    rule: Rule,
    rates: Tensor,
    /// Whether the rule reads the target's distribution at every position.
    reads: bool,
    /// Whether the drafts' distributions are kept from the step that proposes them to the one
    /// that verifies them (`Acceptance::keeps_distributions`).
    keeps: bool,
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
    /// The drafter the deployment composes, whose draft cache the model declares, and the
    /// rank's tensor split it declares it over.
    drafter: Option<(dspark::Config, Split)>,
    /// The drafter and its verification rule, when the deployment drafts.
    speculation: Option<Speculation>,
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

        // The drafter a deployment composes (`speculative_config.model`); one that drafts states
        // it, and one that does not may state it to lay out its draft cache.
        let drafter = match checkpoint.file(DRAFTER_CONFIG) {
            Ok(json) => Some(dspark::Config::read(&json)?),
            Err(_) if drafts == 0 => None,
            Err(error) => return Err(error),
        };
        let norm = norm_weight(weights.at("norm"), hidden)?;
        let speculation = match (&drafter, drafts) {
            (Some(drafter), 1..) => Some(speculation(&config, drafter, (checkpoint, mesh), &norm)?),
            _ => None,
        };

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
            norm,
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
            drafter: drafter.map(|drafter| (drafter, mesh.tensor)),
            speculation,
        })
    }

    fn contexts(&self) -> ErgoState {
        let (heads, head_dim, [(local, window), (global, _)]) = self.kv;
        let drafts = self
            .speculation
            .as_ref()
            .map_or(0, |speculation| speculation.drafter.drafts());
        ErgoState {
            local: attention_context(local, heads, head_dim, DType::Bf16).window(window),
            global: attention_context(global, heads, head_dim, DType::Bf16),
            drafter: self
                .drafter
                .as_ref()
                .map(|(config, split)| Drafter::context(config, *split, DType::Bf16, drafts)),
        }
    }

    /// The prompt positions no step was issued for, as one prompt step; once every prompt
    /// position is issued, a verification of the token the request continues from and the
    /// drafter's proposals after it, or a decode of that token alone without a drafter. The
    /// choice reads the host's facts only (`unissued`), so it waits for no step in flight.
    fn next(&self, request: &Request) -> Option<Forward> {
        match (request.unissued(), &self.speculation) {
            (0, Some(speculation)) => Some(Forward::new(
                VERIFY,
                speculation.drafter.drafts() as u32 + 1,
            )),
            (0, None) => Some(Forward::new("forward", 1)),
            (left, _) => Some(Forward::new("forward", left)),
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

        // The residual stream after each of the drafter's target layers, written directly in BF16
        // into its `[tokens, hidden]` column slice of the pre-allocated `[tokens, targets · hidden]`
        // buffer inside the target layer's FFN `boundary_partial` kernel (eliminating 5 casts and
        // 5 `concat` copies per step).
        let targets = self
            .speculation
            .as_ref()
            .map_or(&[][..], |speculation| &speculation.targets[..]);
        let hidden = residual.width();
        let mut captured_buf = (!targets.is_empty())
            .then(|| Tensor::temporary(&[residual.len(), targets.len() * hidden], DType::Bf16));

        for (index, layer) in self.layers.iter().enumerate() {
            let next_norm = match self.layers.get(index + 1) {
                Some(next) => &next.attention_norm,
                None => &self.norm,
            };
            let (rope, context) = match layer.local {
                true => (Some((&cos, &sin)), &mut batch.contexts.local),
                false => (None, &mut batch.contexts.global),
            };

            let attended = match layer.attention.over() {
                Some(axis) => {
                    let mut buf = symmetric_staging_or_temp(
                        axis,
                        AR_GRN_STAGING,
                        input.len(),
                        input.width(),
                        input.dtype(),
                    )?;
                    let over = layer
                        .attention
                        .forward_into(&input, rope, context, layer.slot, &mut buf)?;
                    Partial::new(buf, over)
                }
                None => layer.attention.forward(&input, rope, context, layer.slot)?,
            };
            input = boundary_partial(
                attended,
                None,
                &layer.attended,
                &mut residual,
                &layer.ffn_norm,
                self.eps,
                None,
                0,
            )?;

            let mut capture_slot = match (
                targets.iter().position(|&t| t == index),
                captured_buf.as_mut(),
            ) {
                (Some(slot), Some(buf)) => Some(buf.narrow(1, slot * hidden, hidden)?),
                _ => None,
            };

            input = match &layer.feed_forward {
                FeedForward::Dense(mlp) => {
                    let fed = match mlp.over() {
                        Some(axis) => {
                            let mut buf = symmetric_staging_or_temp(
                                axis,
                                AR_GRN_STAGING,
                                input.len(),
                                input.width(),
                                input.dtype(),
                            )?;
                            let over = mlp.forward_into(&input, &mut buf)?;
                            Partial::new(buf, over)
                        }
                        None => mlp.forward(&input)?,
                    };
                    boundary_partial(
                        fed,
                        None,
                        &layer.fed,
                        &mut residual,
                        next_norm,
                        self.eps,
                        capture_slot.as_mut(),
                        0,
                    )?
                }
                FeedForward::Routed(routed) => {
                    let combined = routed.router_and_shared_up.forward_as(&input, DType::F32)?;
                    let scores = combined.narrow(1, 0, routed.num_experts)?;
                    let shared_mid =
                        combined.narrow(1, routed.num_experts, routed.shared_local)?;
                    match (routed.experts.over(), routed.shared_down.over()) {
                        (Some(axis), Some(shared_axis)) if axis == shared_axis => {
                            // Publish `shared_slot` and `fed_slot` directly from `combine_normed`
                            // into `AllReduceGatedResidualNorm`'s symmetric buffer when eligible
                            // (eliminating local HBM round-trips and overlapping 2-tray NVSwitch
                            // flight with `combine_normed` compute).
                            let tokens = input.len();
                            let both = symmetric_staging_or_temp(
                                axis,
                                AR_GRN_STAGING,
                                2 * tokens,
                                hidden,
                                input.dtype(),
                            )?;
                            let publish_mode = {
                                let mut fed_slot = both.narrow(0, 0, tokens)?;
                                let mut shared_slot = both.narrow(0, tokens, tokens)?;
                                let (_, mode) = routed.experts.forward_with_shared_for_grn(
                                    &input,
                                    &scores,
                                    &shared_mid,
                                    &routed.shared_down,
                                    activation::RELU2,
                                    &mut fed_slot,
                                    &mut shared_slot,
                                    Some(axis),
                                )?;
                                mode
                            };
                            drop((scores, shared_mid, combined));
                            boundary_partial(
                                Partial::new(both, Some(axis)),
                                Some(&routed.shared_norm),
                                &layer.fed,
                                &mut residual,
                                next_norm,
                                self.eps,
                                capture_slot.as_mut(),
                                publish_mode,
                            )?
                        }
                        _ => {
                            let mut fed_buf = input.like();
                            let mut shared_buf = input.like();
                            let fed_axis = routed.experts.forward_with_shared_into(
                                &input,
                                &scores,
                                &shared_mid,
                                &routed.shared_down,
                                activation::RELU2,
                                &mut fed_buf,
                                &mut shared_buf,
                            )?;
                            drop((scores, shared_mid, combined));
                            let fed = Partial::new(fed_buf, fed_axis).reduce()?;
                            let shared =
                                Partial::new(shared_buf, routed.shared_down.over()).reduce()?;
                            let next_in = boundary(
                                (Some(&fed), Some((&shared, &routed.shared_norm))),
                                Some(&layer.fed),
                                &mut residual,
                                next_norm,
                                self.eps,
                            )?;
                            if let Some(cap) = capture_slot.as_mut() {
                                let cast = residual.to_dtype(DType::Bf16)?;
                                cap.slice_set(&cast, 0, 0)?;
                            }
                            next_in
                        }
                    }
                }
            };
        }
        drop((cos, sin, residual));

        let verify = batch.function() == VERIFY;
        let reads_logits = verify && self.speculation.as_ref().is_some_and(|spec| spec.reads);
        let greedy =
            !reads_logits && batch.sampling.shape().len() == 2 && batch.sampling.width() == 0;
        let (chosen, logits) = if greedy {
            (self.lm_head.greedy_argmax(&input, batch.logits)?, None)
        } else {
            let logits = self.lm_head.forward(&input, batch.logits)?;
            let chosen = sample(&logits, batch.sampling)?;
            (chosen, Some(logits))
        };
        let Some(speculation) = &self.speculation else {
            return Ok(Outputs::tokens(chosen).hidden(input));
        };

        // A verification judges the drafts that stand and commits the token after them; its
        // drafter, like a prompt chunk's, then drafts after the token the step committed last.
        let (tokens, commit) = match verify {
            true => {
                let (committed, commit) = self.accept(speculation, batch, chosen, logits)?;
                (committed, Some(commit))
            }
            false => (chosen, None),
        };
        let captured = captured_buf.ok_or_else(|| {
            Error::new("the DSpark drafter requires target layer captures")
        })?;
        let context =
            batch.contexts.drafter.as_mut().ok_or_else(|| {
                Error::new("the DSpark drafter drafts without a lent draft cache")
            })?;
        let proposal = speculation.drafter.propose(
            &dspark::Step {
                captured: &captured,
                positions: batch.positions,
                offsets: batch.offsets,
                logits: batch.logits,
                following: batch.following,
                chosen: &tokens,
                commit: commit.as_ref(),
                parameters: batch.sampling,
                draws: batch.draws,
            },
            &dspark::Target {
                embedding: &self.embed_tokens,
                head: &self.lm_head,
            },
            context,
        )?;
        drop(captured);

        let outputs = Outputs::tokens(tokens).propose(proposal).hidden(input);
        Ok(match commit {
            Some(commit) => outputs.commit(commit),
            None => outputs,
        })
    }

    /// The head's FP32 logits of normalized hidden rows, as the forward projects its chosen
    /// rows.
    fn compute_logits(&self, hidden: &Tensor) -> Result<Tensor> {
        self.lm_head.project(hidden)
    }
}

impl Ergo {
    /// Which drafts of a verification stand, by `speculation`'s rule over the target's `chosen`
    /// tokens, or over its distributions (its `logits`, `[tokens, vocabulary]` F32, overwritten
    /// with the distribution its sampler draws each position's token from) and the drafts'
    /// distributions the slots keep: the committed token after each position and each
    /// position's commit flag, `[tokens]` U32 each.
    fn accept(
        &self,
        speculation: &Speculation,
        batch: &Batch<'_, ErgoState>,
        chosen: Tensor,
        mut logits: Option<Tensor>,
    ) -> Result<(Tensor, Tensor)> {
        let tokens = batch.ids.len();
        let unbound = Tensor::unbound();
        if speculation.reads {
            let target = logits.as_mut().ok_or_else(|| {
                Error::new("verification reads target distributions without target logits")
            })?;
            distribution(target)?;
        }

        let mut commit = Tensor::temporary(&[tokens], DType::U32);
        let mut committed = Tensor::temporary(&[tokens], DType::U32);
        call::<Accept>(AcceptArgs {
            chosen: if speculation.reads { &unbound } else { &chosen },
            ids: batch.ids,
            parents: batch.parents,
            offsets: batch.offsets,
            rule: speculation.rule,
            rates: &speculation.rates,
            draws: batch.draws,
            target: if speculation.reads {
                logits.as_ref().unwrap_or(&unbound)
            } else {
                &unbound
            },
            draft: if speculation.keeps {
                batch.draft
            } else {
                &unbound
            },
            draft_rows: if speculation.keeps {
                batch.draft_rows
            } else {
                &unbound
            },
            commit: &mut commit,
            committed: &mut committed,
        })?;
        Ok((committed, commit))
    }
}

/// The DSpark drafter of `drafter`'s configuration at the checkpoint's drafter component, for the
/// deployment's drafts and acceptance, over Ergo of `config` on the rank `mesh` places: its target
/// layers each a layer of Ergo, read in the order the forward passes them. The acceptance rates
/// go to the device of `device`.
fn speculation(
    config: &Config,
    drafter: &dspark::Config,
    (checkpoint, mesh): (&Checkpoint, &DeviceMesh),
    device: &Tensor,
) -> Result<Speculation> {
    let mut targets = drafter.dflash_config.target_layer_ids.clone();
    targets.sort_unstable();
    targets.dedup();
    if targets.len() != drafter.dflash_config.target_layer_ids.len()
        || targets
            .last()
            .is_some_and(|layer| *layer >= config.num_hidden_layers)
        || drafter.hidden_size != config.hidden_size
    {
        return Err(Error::new(format!(
            "a DSpark drafter of hidden size {} reading layers {:?} of Ergo's {} of {}: distinct \
             layers of a target of its width expected",
            drafter.hidden_size,
            drafter.dflash_config.target_layer_ids,
            config.num_hidden_layers,
            config.hidden_size
        )));
    }

    let acceptance = checkpoint.acceptance();
    let keeps = acceptance.keeps_distributions();
    let drafted = acceptance.drafting == evoserve::progress::Drafting::Sampled;
    let opened = Drafter::open(
        drafter,
        &checkpoint.weights(DType::Bf16).at(DRAFTER),
        mesh,
        (config.vocab_size, checkpoint.drafts()),
        (acceptance.drafting, keeps),
    )?;
    let rates = &acceptance.rates;
    let rates = Tensor::host(rates, &[rates.len()])?;

    Ok(Speculation {
        drafter: opened,
        targets,
        rule: acceptance.rule,
        rates: rates.to_device(device)?,
        reads: acceptance.rule.reads_distributions(drafted),
        keeps,
    })
}

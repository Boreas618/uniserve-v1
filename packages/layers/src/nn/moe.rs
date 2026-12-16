//! Mixture-of-experts layers: a routed block ([`Moe`]) and a routed block with a gated shared
//! expert beside it ([`SparseMoe`]).
//!
//! A routed block's weights are the stacks of the experts this rank holds, in the order of the
//! block's slots ([`crate::ops::moe`]), loaded by the model package from its checkpoint in the
//! representation it stores them in ([`StackedExpertWeights`], `LocalExperts::modules`) for the experts
//! [`Routing::held`] names.

use std::ops::Range;

use hlse::checkpoint::Weights;
use hlse::compute::{self, collective};
use hlse::kernel::call;
use hlse::mesh::{Axis, DeviceMesh};
use hlse::tensor::{DType, Tensor};
use hlse::{Error, Result};
use serde::Deserialize;

use super::experts::{LocalExperts, Nvfp4Product, Nvfp4Stacks, Routes, StackedExpertWeights};
use super::linear::{Linear, Partial, RowLinear};
use super::mlp::Mlp;
use crate::ops::{
    ActLinear, ActLinearArgs, Mxfp4SparseExperts, Mxfp4SparseExpertsArgs, Nvfp4FusedMoe,
    RoutedExperts, RoutedExpertsArgs, SharedExpertAdd, SharedExpertAddArgs, SigmoidGatedAdd,
    SigmoidGatedAddArgs, SiluAndMul, SiluAndMulArgs, SparseExperts, SparseExpertsArgs, TensorExt,
    TopkSigmoid, TopkSigmoidArgs, TopkSoftmax, TopkSoftmaxArgs, activation,
};
use crate::quantization::Quantization;

/// Shared routed mixture-of-experts dimensions (`num_experts` / `n_routed_experts`,
/// `num_experts_per_tok`, `moe_intermediate_size`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
pub struct MoeConfig {
    #[serde(alias = "n_routed_experts")]
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub moe_intermediate_size: usize,
}

impl MoeConfig {
    /// Builds a [`Routing`] descriptor for a block of rows `hidden` wide.
    #[must_use]
    pub fn routing(self, hidden: usize, renormalize: bool, block: String) -> Routing {
        Routing {
            experts: self.num_experts,
            top: self.num_experts_per_tok,
            renormalize,
            hidden,
            block,
        }
    }
}

/// Routed experts plus a shared expert ([`SparseMoe`]), normalizing HF's
/// `shared_expert_intermediate_size` and `shared_intermediate_size` aliases at load time.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
pub struct SparseMoeConfig {
    #[serde(flatten)]
    pub routed: MoeConfig,
    #[serde(alias = "shared_intermediate_size")]
    pub shared_expert_intermediate_size: usize,
}

/// How a routed block selects experts.
#[derive(Clone, Debug)]
pub struct Routing {
    pub experts: usize,
    pub top: usize,
    pub renormalize: bool,
    /// The width of the token rows the block routes: the hidden state its experts read and
    /// write, which an expert exchange moves between ranks.
    pub hidden: usize,
    /// The block's name among the deployment's routed blocks (`moe_config.expert_order`), empty
    /// for a block outside the decoder stack.
    pub block: String,
}

impl Routing {
    /// Declares the block to the base, each expert `width` columns wide on this rank over rows
    /// [`Self::hidden`] wide, and the
    /// experts the rank `mesh` places holds: its window of the block's slots, which the
    /// deployment's expert order of the block fills, or the checkpoint's own order without one.
    ///
    /// # Errors
    ///
    /// The base's refusal of the declaration, or an order that is no permutation of the block's
    /// experts.
    pub fn held(&self, mesh: &DeviceMesh, width: usize) -> Result<LocalExperts> {
        let order = hlse::base::routed(&self.block, self.experts, self.top, width, self.hidden)?;
        let window = mesh.experts.range(self.experts);
        if order.is_empty() {
            return Ok(LocalExperts {
                experts: window.clone().collect(),
                first: window.start,
                slots: (0..self.experts as u32).collect(),
            });
        }

        let mut slots = vec![u32::MAX; self.experts];
        for (slot, expert) in order.iter().enumerate() {
            match slots.get_mut(*expert as usize) {
                Some(entry) if *entry == u32::MAX => *entry = slot as u32,
                _ => {
                    return Err(hlse::Error::new(format!(
                        "the order of {} is no permutation of its {} experts",
                        self.block, self.experts
                    )));
                }
            }
        }
        if order.len() != self.experts {
            return Err(hlse::Error::new(format!(
                "the order of {} names {} of its {} experts",
                self.block,
                order.len(),
                self.experts
            )));
        }
        Ok(LocalExperts {
            experts: order[window.clone()]
                .iter()
                .map(|expert| *expert as usize)
                .collect(),
            first: window.start,
            slots,
        })
    }
}

/// How a block's router turns its scores into each token's routes.
pub enum Scoring {
    /// A softmax over the experts ([`TopkSoftmax`]), the top-k renormalized when the block's
    /// routing states it.
    Softmax,
    /// Sigmoid scores, the top-k chosen by score plus `bias` (`[experts]` F32 on the device),
    /// weighted by score (renormalized when the block's routing states it) times `scale`, and
    /// rounded to BF16 when `rounded` ([`TopkSigmoid`]).
    Sigmoid {
        bias: Tensor,
        scale: f32,
        rounded: bool,
    },
}

/// A block of routed experts on one rank: the router's choice over its scores, and the held
/// experts' products of each token's routes.
pub struct Moe {
    scoring: Scoring,
    /// The experts' activation ([`activation`]).
    activation: usize,
    /// Each held expert's RMSNorm weight of its routes' outputs (`[held, hidden]` F32) and the
    /// norm's epsilon; unbound for a block whose experts' outputs are summed as they are.
    norm: (Tensor, f32),
    stacks: StackedExpertWeights,
    /// `[experts]` U32 on the device: each expert's slot ([`LocalExperts::slots`]).
    slots: Tensor,
    /// Whether this rank holds every expert in checkpoint id order (`0..experts`).
    identity_slots: bool,
    routing: Routing,
    first: usize,
    /// The axis this rank's sum of its experts' products runs over: the tensor axis when its
    /// ranks hold different experts or blocks of every expert's width, none when the rank holds
    /// every expert whole or an expert group exchanges the routes.
    over: Option<Axis>,
    exchanges: bool,
}

impl Moe {
    /// The block over the stacks of the experts `held` names, in the representation their
    /// checkpoint stores them in ([`StackedExpertWeights`]), at the rank `mesh` places.
    pub fn new(
        stacks: StackedExpertWeights,
        routing: Routing,
        held: &LocalExperts,
        mesh: &DeviceMesh,
    ) -> Result<Self> {
        let slots = Tensor::host(&held.slots, &[held.slots.len()])?.to_device(stacks.tensor())?;
        let identity_slots = held.identity(routing.experts);
        let exchanges = mesh.exchanges_experts();

        Ok(Self {
            scoring: Scoring::Softmax,
            activation: activation::SILU,
            norm: (Tensor::unbound(), 0.0),
            over: (mesh.tensor.parts > 1 && !exchanges).then_some(Axis::Tensor),
            first: held.first,
            exchanges,
            stacks,
            slots,
            identity_slots,
            routing,
        })
    }

    /// This block, its router scoring as `scoring` states.
    #[must_use]
    pub fn scoring(mut self, scoring: Scoring) -> Self {
        self.scoring = scoring;
        self
    }

    /// This block, its experts applying `activation` ([`activation`]): the stacks are the
    /// activation's, a non-gated one's first product holding no gate rows.
    #[must_use]
    pub fn activation(mut self, activation: usize) -> Self {
        self.activation = activation;
        self
    }

    /// This block, each route's output normalized by its expert's RMSNorm before the weighted
    /// sum: `norm` is each held expert's weight (`[held, hidden]` F32), `eps` the norm's. The
    /// norm reads a route's whole output, so the rank holds its experts whole: a share of each
    /// expert's width is refused.
    ///
    /// # Errors
    ///
    /// The rank holds a share of each expert's width (`DeviceMesh::expert_tensor`), whose route
    /// outputs are partial sums no norm can be applied to.
    pub fn normed(mut self, norm: Tensor, eps: f32, mesh: &DeviceMesh) -> Result<Self> {
        if mesh.expert_tensor().parts > 1 {
            return Err(hlse::Error::new(format!(
                "the experts of {} normalize each route's output, which needs every expert whole \
                 on its rank, and this rank holds 1/{} of each one's width: state \
                 moe_config.expert_parallel",
                self.routing.block,
                mesh.expert_tensor().parts
            )));
        }
        self.norm = (norm, eps);
        Ok(self)
    }

    /// The axis this rank's sum of its experts' products runs over (`None` when the rank holds
    /// every expert whole or an expert group exchanges routes).
    pub fn over(&self) -> Option<Axis> {
        self.over
    }

    /// Writes this rank's addend of the routed experts' weighted sum over `x` (`[tokens, hidden]`)
    /// into `out` (contiguous `[tokens, hidden]` of `x`'s dtype), returning the axis that addend
    /// sums over.
    pub fn forward_into(
        &self,
        x: &Tensor,
        scores: &Tensor,
        out: &mut Tensor,
    ) -> Result<Option<Axis>> {
        let tokens = x.len();
        let top = self.routing.top;

        let mut ids = Tensor::temporary(&[tokens, top], DType::U32);
        let mut weights = Tensor::temporary(&[tokens, top], DType::F32);
        match &self.scoring {
            Scoring::Softmax => call::<TopkSoftmax>(TopkSoftmaxArgs {
                scores,
                top,
                renormalize: self.routing.renormalize,
                slots: &self.slots,
                block: &self.routing.block,
                ids: &mut ids,
                weights: &mut weights,
            })?,
            Scoring::Sigmoid {
                bias,
                scale,
                rounded,
            } => call::<TopkSigmoid>(TopkSigmoidArgs {
                scores,
                bias,
                top,
                renormalize: self.routing.renormalize,
                scale: *scale,
                rounded: *rounded,
                slots: &self.slots,
                block: &self.routing.block,
                ids: &mut ids,
                weights: &mut weights,
            })?,
        }

        // An expert group's rows go to the ranks that hold their experts, whose products of
        // every rank's rows come back summed; a rank of no group computes its own rows over the
        // experts it holds.
        if self.exchanges {
            let mut dispatched = collective::dispatch(Axis::Experts, x, &ids, &weights)?;
            drop((ids, weights));

            let received = (&dispatched.hidden, &dispatched.ids, &dispatched.weights);
            self.products(received, &dispatched.live, &mut dispatched.sums)?;
            collective::combine(dispatched, out)?;
            return Ok(None);
        }

        self.products((x, &ids, &weights), &compute::live_rows()?, out)?;
        Ok(self.over)
    }

    /// Writes both this rank's routed-expert addend into `out` and the ungated shared-expert
    /// addend (`shared_down(act(shared_mid))`) into `shared_out`, overlapping the shared expert
    /// with `topk_sigmoid + sort_mxfp8` via [`Mxfp4SparseExperts`] (zero TMEM / 2-CTA cluster
    /// overlap) when the stacks are MXFP4 with sigmoid routing and transposed `shared_down`.
    ///
    /// When `publish_axis` is `Some(axis)` and the CUDA `combine_normed` fast path is eligible for
    /// direct epilogue publish into [`crate::ops::AllReduceGatedResidualNorm`]'s symmetric buffer
    /// along `axis`, publishes directly from `combine_normed` and returns `(over, publish_mode)`
    /// (`1` = Lamport 1-shot, `2` = BT 2-shot, `0` = not pre-published) to pass as `skip_publish`.
    pub fn forward_with_shared(
        &self,
        (x, scores): (&Tensor, &Tensor),
        (shared_mid, shared_down, shared_activation): (&Tensor, &RowLinear, usize),
        (out, shared_out): (&mut Tensor, &mut Tensor),
        publish_axis: Option<Axis>,
    ) -> Result<(Option<Axis>, usize)> {
        if !self.exchanges
            && let StackedExpertWeights::Mxfp4 { up, down } = &self.stacks
            && let Scoring::Sigmoid {
                bias,
                scale,
                rounded,
            } = &self.scoring
            && let Some(down_w) = shared_down.transposed_weight()
        {
            let tokens = x.len();
            let hidden = x.width();
            let can_publish = publish_axis.is_some()
                && tokens > 0
                && self.routing.top > 0
                && self.routing.top <= 32
                && x.dtype() == DType::Bf16
                && out.dtype() == DType::Bf16
                && shared_out.dtype() == DType::Bf16
                && out.strides() == [hidden, 1]
                && shared_out.strides() == [hidden, 1]
                && self.norm.0.is_bound()
                && self.norm.0.dtype() == DType::F32
                && self.norm.0.strides() == [hidden, 1];
            let (publish_axis_code, publish_mode) = match (publish_axis, can_publish) {
                (Some(axis), true) => (
                    axis.code() as usize,
                    super::ar_grn_direct_publish_mode(axis, tokens, hidden)?,
                ),
                _ => (0, 0),
            };
            let live = compute::live_rows()?;
            call::<Mxfp4SparseExperts>(Mxfp4SparseExpertsArgs {
                hidden: x,
                scores,
                bias,
                slots: &self.slots,
                up: &up.values,
                up_scales: &up.scales,
                down: &down.values,
                down_scales: &down.scales,
                live: &live,
                norm: &self.norm.0,
                shared_mid,
                shared_down: down_w,
                eps: self.norm.1,
                scale: *scale,
                top: self.routing.top,
                renormalize: self.routing.renormalize,
                rounded: *rounded,
                experts: self.routing.experts,
                first: self.first,
                activation: self.activation,
                shared_activation,
                shared_transposed: true,
                block: &self.routing.block,
                out,
                shared_out,
                publish_axis: publish_axis_code,
                publish_mode,
            })?;
            return Ok((self.over, publish_mode));
        }
        if let Some(down_w) = shared_down.transposed_weight() {
            call::<ActLinear>(ActLinearArgs {
                input: shared_mid,
                weight: down_w,
                activation: shared_activation,
                transposed: true,
                out: shared_out,
            })?;
        } else {
            let shared_bf16 = shared_mid.to_dtype(x.dtype())?;
            shared_down.forward_into(&shared_bf16, shared_out)?;
        }
        Ok((self.forward_into(x, scores, out)?, 0))
    }

    /// The block's output over `x`, `[tokens, hidden]`, from the router's `scores`
    /// (`[tokens, experts]`, possibly a strided view of a fused projection): this rank's addend
    /// of the routes' weighted sum.
    pub fn forward(&self, x: &Tensor, scores: &Tensor) -> Result<Partial> {
        let mut routed = x.like();
        let over = self.forward_into(x, scores, &mut routed)?;
        Ok(Partial::new(routed, over))
    }

    /// The held experts' weighted sum of each row of `hidden` over its routes `ids` and
    /// `weights`, the leading `live` rows holding a token, into `out`.
    fn products(
        &self,
        (hidden, ids, weights): (&Tensor, &Tensor, &Tensor),
        live: &Tensor,
        out: &mut Tensor,
    ) -> Result<()> {
        let routes = Routes {
            hidden,
            ids,
            weights,
            live,
            experts: self.routing.experts,
            first: self.first,
            activation: self.activation,
            norm: (&self.norm.0, self.norm.1),
        };
        self.stacks.products(routes, out)
    }

    /// Number of routed experts.
    pub fn experts(&self) -> usize {
        self.routing.experts
    }

    /// The NVFP4 stacks when this rank holds every routed expert in checkpoint order (`0..experts`).
    pub fn nvfp4_stacks(&self) -> Option<Nvfp4Stacks<'_>> {
        self.identity_slots.then(|| self.stacks.nvfp4()).flatten()
    }
}

/// One step's routes of a [`SparseMoe`] block for a router outside the block to choose
/// ([`SparseMoe::routes`]), such as a model's normalization kernel that holds each token's router
/// scores, and what that router reads to choose them.
///
/// The router writes `ids` and `weights` as [`TopkSoftmax`] writes them: [`TopkSoftmax`]'s
/// choice over the block's `experts` scores, `top` routes a token, renormalized when
/// `renormalize`, each expert named by its slot (`slots`), with the live rows' routes added into
/// the expert `load`. [`SparseMoe::forward_routed`] sorts and computes them on the rank, so the
/// router writes data only: no index the products address memory by without bounding it.
pub struct ChosenRoutes<'a> {
    /// The experts the router scores.
    pub experts: usize,
    /// The routes of a token.
    pub top: usize,
    /// Whether a token's weights renormalize over its chosen experts.
    pub renormalize: bool,
    /// `[experts]` U32 on the device: each expert's slot.
    pub slots: &'a Tensor,
    /// `[1]` U32: the step's leading rows that hold a token, unbound where every row does
    /// (`compute::live_rows`).
    pub live: Tensor,
    /// The block's expert load the live rows' routes add into, by expert, unbound where the step
    /// counts none (`compute::expert_load`).
    pub load: Tensor,
    /// `[tokens, top]` U32: each route's slot.
    pub ids: Tensor,
    /// `[tokens, top]` F32: each route's weight.
    pub weights: Tensor,
}

/// Routed experts with a sigmoid-gated shared expert beside them:
/// `out = routed(x) + sigmoid(shared_gate(x)) · shared(x)`.
pub struct SparseMoe {
    experts: Moe,
    gate: SparseGate,
}

enum SparseGate {
    /// The router, the shared expert and its gate, each its own projection.
    Separate {
        router: Linear,
        shared_expert: Mlp,
        shared_gate: Linear,
    },
    /// The router and the shared expert's gate as one `[experts + 1, hidden]` projection.
    Fused {
        shared_expert: Mlp,
        fused_gate: Linear,
    },
    /// Single `[experts + gate_stride + 2 * local_intermediate, hidden]` projection producing
    /// `[router_scores | shared_expert_gate (padded to 8-row alignment) | shared_gate_proj |
    /// shared_up_proj]` in one 16-byte-aligned GEMM, and the shared expert's down projection.
    FusedWithShared {
        projection: Linear,
        gate_stride: usize,
        local_intermediate: usize,
        down: RowLinear,
    },
}

impl SparseMoe {
    /// The block with its own `router`, `shared_expert` and `shared_expert_gate` projections.
    pub fn new(
        experts: Moe,
        router: Linear,
        shared_expert: Mlp,
        shared_expert_gate: Linear,
    ) -> Self {
        Self {
            experts,
            gate: SparseGate::Separate {
                router,
                shared_expert,
                shared_gate: shared_expert_gate,
            },
        }
    }

    /// The block whose router and shared-expert gate weights are concatenated into one
    /// `[experts + 1, hidden]` linear projection (one GEMM fewer per layer).
    pub fn fused(experts: Moe, shared_expert: Mlp, fused_gate: Linear) -> Self {
        Self {
            experts,
            gate: SparseGate::Fused {
                shared_expert,
                fused_gate,
            },
        }
    }

    /// The block whose router, shared-expert gate (padded to `gate_stride` rows for 16-byte
    /// tensor-core GEMM and strided-load alignment), and shared-expert `gate_proj` + `up_proj`
    /// weights are concatenated into one projection (two GEMMs fewer per layer).
    pub fn fused_with_shared(
        experts: Moe,
        projection: Linear,
        gate_stride: usize,
        local_intermediate: usize,
        down: RowLinear,
    ) -> Self {
        Self {
            experts,
            gate: SparseGate::FusedWithShared {
                projection,
                gate_stride,
                local_intermediate,
                down,
            },
        }
    }

    /// Opens a routed softmax-top-k MoE block with a sigmoid-gated shared expert at `weights`
    /// (`<layer>.mlp`), fusing `[gate, shared_expert_gate (8-row aligned),
    /// shared_expert.gate_proj, shared_expert.up_proj]` into one input projection.
    ///
    /// Supports both stacked Hugging Face expert tensors (`experts.gate_up_proj` /
    /// `experts.down_proj`) and per-expert module checkpoints (`experts.<e>.{up,gate,down}_proj`).
    pub fn open(
        hidden_size: usize,
        config: &SparseMoeConfig,
        weights: Weights<'_>,
        quantization: &Quantization,
        mesh: &DeviceMesh,
        block: String,
    ) -> Result<Self> {
        Self::open_with::<Nvfp4FusedMoe>(
            hidden_size,
            config,
            weights,
            quantization,
            mesh,
            block,
            None,
        )
    }

    /// Like [`Self::open`], using `product` for per-expert NVFP4 routed stacks when this rank
    /// holds every expert in checkpoint id order (`LocalExperts::identity`).
    pub fn open_with<P: Nvfp4Product + 'static>(
        hidden_size: usize,
        config: &SparseMoeConfig,
        weights: Weights<'_>,
        quantization: &Quantization,
        mesh: &DeviceMesh,
        block: String,
        product: Option<P>,
    ) -> Result<Self> {
        // 8 BF16 elements = 16 bytes, keeping the fused GEMM N dimension and every strided output
        // slice 16-byte aligned for tensor-core GEMM, `topk_softmax`, and `silu_and_mul`.
        const ALIGN_ROWS: usize = 8;

        let (experts, intermediate) = (
            config.routed.num_experts,
            config.routed.moe_intermediate_size,
        );
        let width = mesh.expert_tensor();
        if !experts.is_multiple_of(mesh.experts.parts as usize)
            || !intermediate.is_multiple_of(width.parts as usize)
        {
            return Err(Error::new(format!(
                "{experts} experts of {intermediate} columns over {} expert and {} tensor ranks",
                mesh.experts.parts, width.parts
            )));
        }

        let routing = config.routed.routing(hidden_size, true, block);
        let columns = width.range(intermediate);
        let held = routing.held(mesh, columns.len())?;

        let stacks = weights.at("experts");
        let stacks = if stacks.at("gate_up_proj").holds()? {
            held.stacked(&stacks, (hidden_size, intermediate), &columns)?
        } else if let Some(product) = product.filter(|_| held.identity(experts)) {
            held.modules_with(
                &stacks,
                quantization,
                (experts, hidden_size),
                &columns,
                product,
            )?
        } else {
            held.modules(&stacks, quantization, (experts, hidden_size), &columns)?
        };

        let shared_rows = mesh.tensor.range(config.shared_expert_intermediate_size);
        let local_shared = shared_rows.len();
        let gate_stride = (experts + 1).next_multiple_of(ALIGN_ROWS) - experts;
        let gate_run = 0..experts;
        let shared_gate_runs: Vec<Range<usize>> = (0..gate_stride).map(|_| 0..1).collect();
        let shared_runs = std::slice::from_ref(&shared_rows);
        let shared_weights = weights.at("shared_expert");
        let fused_in = Linear::concat(
            quantization,
            hidden_size,
            &[
                (weights.at("gate"), std::slice::from_ref(&gate_run)),
                (
                    weights.at("shared_expert_gate"),
                    shared_gate_runs.as_slice(),
                ),
                (shared_weights.at("gate_proj"), shared_runs),
                (shared_weights.at("up_proj"), shared_runs),
            ],
        )?;
        let shared_down = RowLinear::new(
            shared_weights.at("down_proj"),
            quantization,
            config.shared_expert_intermediate_size,
            hidden_size,
            mesh.tensor,
        )?;

        Ok(Self::fused_with_shared(
            Moe::new(stacks, routing, &held, mesh)?,
            fused_in,
            gate_stride,
            local_shared,
            shared_down,
        ))
    }

    /// The NVFP4 stacks when this rank holds every routed expert in checkpoint order (`0..experts`).
    pub fn nvfp4_stacks(&self) -> Option<Nvfp4Stacks<'_>> {
        self.experts.nvfp4_stacks()
    }

    /// The block's output over `x`: this rank's addend of the routed experts' and the gated
    /// shared expert's sum, which reduces once.
    pub fn forward(&self, x: &Tensor) -> Result<Partial> {
        let experts = self.experts.experts();
        match &self.gate {
            SparseGate::FusedWithShared {
                projection,
                gate_stride,
                local_intermediate,
                down,
            } => {
                let combined = projection.forward(x)?;
                self.forward_fused_with_shared(
                    x,
                    &combined,
                    *gate_stride,
                    *local_intermediate,
                    down,
                )
            }
            SparseGate::Fused {
                shared_expert,
                fused_gate,
            } => {
                let combined = fused_gate.forward(x)?;
                let scores = combined.narrow(1, 0, experts)?;
                let gate = combined.narrow(1, experts, 1)?;
                let routed = self.experts.forward(x, &scores)?;
                drop(scores);

                gated_sum(routed, shared_expert.forward(x)?, &gate)
            }
            SparseGate::Separate {
                router,
                shared_expert,
                shared_gate,
            } => {
                let scores = router.forward(x)?;
                let gate = shared_gate.forward(x)?;

                // Fuse routing, routed BF16 experts, SwiGLU shared-expert activation/down, and
                // sigmoid-gated combine through `SparseExperts` when weights are dense BF16 on
                // the same reduction axis (no weight-layout change required).
                let local_intermediate = shared_expert.local_intermediate();
                if !self.experts.exchanges
                    && matches!(self.experts.scoring, Scoring::Softmax)
                    && self.experts.activation == activation::SILU
                    && !self.experts.norm.0.is_bound()
                    && let StackedExpertWeights::Dense {
                        up_gate,
                        down: routed_down,
                    } = &self.experts.stacks
                    && let Some(shared_down) = shared_expert.down_dense_weight()
                    && self.experts.over == shared_expert.over()
                    && x.dtype() == DType::Bf16
                    && scores.dtype() == DType::Bf16
                    && gate.dtype() == DType::Bf16
                    && up_gate.dtype() == DType::Bf16
                    && shared_down.dtype() == DType::Bf16
                    && local_intermediate.is_multiple_of(16)
                    && shared_down.len().is_multiple_of(8)
                {
                    let both = shared_expert.gate_up_forward(x)?;
                    let sg = both.narrow(1, 0, local_intermediate)?;
                    let su = both.narrow(1, local_intermediate, local_intermediate)?;
                    let mut out = x.like();
                    call::<SparseExperts>(SparseExpertsArgs {
                        hidden: x,
                        scores: &scores,
                        slots: &self.experts.slots,
                        up_gate,
                        down: routed_down,
                        shared_gate: &sg,
                        shared_up: &su,
                        router_gate: &gate,
                        shared_down,
                        live: &compute::live_rows()?,
                        top: self.experts.routing.top,
                        renormalize: self.experts.routing.renormalize,
                        experts: self.experts.routing.experts,
                        first: self.experts.first,
                        activation: activation::SILU,
                        block: &self.experts.routing.block,
                        out: &mut out,
                    })?;
                    return Ok(Partial::new(out, self.experts.over));
                }

                let routed = self.experts.forward(x, &scores)?;
                gated_sum(routed, shared_expert.forward(x)?, &gate)
            }
        }
    }

    /// Runs the block over `x` using a precomputed fused router + shared-expert input projection
    /// (`[tokens, experts + gate_stride + 2 * local_intermediate]`), skipping `projection.forward`.
    pub fn forward_projected(&self, x: &Tensor, combined: &Tensor) -> Result<Partial> {
        match &self.gate {
            SparseGate::FusedWithShared {
                gate_stride,
                local_intermediate,
                down,
                ..
            } => {
                self.forward_fused_with_shared(x, combined, *gate_stride, *local_intermediate, down)
            }
            _ => self.forward(x),
        }
    }

    /// The routes of a step of `tokens` rows for a router outside the block to choose
    /// ([`ChosenRoutes`]), which [`Self::forward_routed`] then computes. `None` for a block
    /// whose products do not run fused with its shared expert ([`RoutedExperts`]): a gate other
    /// than the projection fused with the shared expert's, a router other than a softmax, an
    /// expert exchange, normalized routes, or stacks other than dense BF16.
    ///
    /// # Errors
    ///
    /// The base's refusal of the step's live rows or expert load.
    pub fn routes(&self, tokens: usize) -> Result<Option<ChosenRoutes<'_>>> {
        let SparseGate::FusedWithShared {
            local_intermediate,
            down,
            ..
        } = &self.gate
        else {
            return Ok(None);
        };
        if self.fused_products(down, *local_intermediate).is_none() {
            return Ok(None);
        }

        let routing = &self.experts.routing;
        let top = routing.top;
        Ok(Some(ChosenRoutes {
            experts: routing.experts,
            top,
            renormalize: routing.renormalize,
            slots: &self.experts.slots,
            live: compute::live_rows()?,
            load: compute::expert_load(&routing.block)?,
            ids: Tensor::temporary(&[tokens, top], DType::U32),
            weights: Tensor::temporary(&[tokens, top], DType::F32),
        }))
    }

    /// The block's output over `x` from `combined`, the fused router and shared-expert input
    /// projection (as [`Self::forward_projected`]), whose routes a router outside the block
    /// already chose into `routes` ([`Self::routes`]): the routed and the shared experts in one
    /// [`RoutedExperts`] call, without a router launch of the block's own.
    ///
    /// # Errors
    ///
    /// A block [`Self::routes`] gives no routes for, or the operator's refusal.
    pub fn forward_routed(
        &self,
        x: &Tensor,
        combined: &Tensor,
        routes: ChosenRoutes<'_>,
    ) -> Result<Partial> {
        let SparseGate::FusedWithShared {
            gate_stride,
            local_intermediate,
            down,
            ..
        } = &self.gate
        else {
            return Err(hlse::Error::new(
                "a block takes routes chosen outside it with its shared expert's projection fused",
            ));
        };
        let Some((up_gate, routed_down, shared_down)) =
            self.fused_products(down, *local_intermediate)
        else {
            return Err(hlse::Error::new(
                "a block takes routes chosen outside it with dense BF16 products alone",
            ));
        };

        let experts = self.experts.experts();
        let gate = combined.narrow(1, experts, 1)?;
        let shared = experts + gate_stride;
        let shared_gate = combined.narrow(1, shared, *local_intermediate)?;
        let shared_up = combined.narrow(1, shared + local_intermediate, *local_intermediate)?;

        let mut out = x.like();
        call::<RoutedExperts>(RoutedExpertsArgs {
            hidden: x,
            ids: &routes.ids,
            weights: &routes.weights,
            up_gate,
            down: routed_down,
            shared_gate: &shared_gate,
            shared_up: &shared_up,
            router_gate: &gate,
            shared_down,
            live: &routes.live,
            experts: self.experts.routing.experts,
            first: self.experts.first,
            activation: activation::SILU,
            out: &mut out,
        })?;
        Ok(Partial::new(out, self.experts.over))
    }

    /// The routed stacks (`up_gate`, `down`) and the shared expert's down weight when the
    /// routed experts and the shared expert's down projection run fused in one operator
    /// ([`SparseExperts`], [`RoutedExperts`]): a softmax router without an expert exchange,
    /// SwiGLU experts whose routes sum unnormalized, dense BF16 stacks and a dense BF16 shared
    /// down projection over the routed sum's reduction axis, of whole 16-column blocks of
    /// `local_intermediate` and whole 8-row blocks of output features.
    fn fused_products<'s>(
        &'s self,
        down: &'s RowLinear,
        local_intermediate: usize,
    ) -> Option<(&'s Tensor, &'s Tensor, &'s Tensor)> {
        let experts = &self.experts;
        let StackedExpertWeights::Dense {
            up_gate,
            down: routed_down,
        } = &experts.stacks
        else {
            return None;
        };
        let shared_down = down.dense_weight()?;
        let fused = !experts.exchanges
            && matches!(experts.scoring, Scoring::Softmax)
            && experts.activation == activation::SILU
            && !experts.norm.0.is_bound()
            && experts.over == down.over()
            && up_gate.dtype() == DType::Bf16
            && shared_down.dtype() == DType::Bf16
            && local_intermediate.is_multiple_of(16)
            && shared_down.len().is_multiple_of(8);
        fused.then_some((up_gate, routed_down, shared_down))
    }

    fn forward_fused_with_shared(
        &self,
        x: &Tensor,
        combined: &Tensor,
        gate_stride: usize,
        local_intermediate: usize,
        down: &RowLinear,
    ) -> Result<Partial> {
        let experts = self.experts.experts();
        let scores = combined.narrow(1, 0, experts)?;
        let gate = combined.narrow(1, experts, 1)?;
        let shared = experts + gate_stride;
        let shared_gate = combined.narrow(1, shared, local_intermediate)?;
        let shared_up = combined.narrow(1, shared + local_intermediate, local_intermediate)?;

        // When both the routed experts and the shared expert's down projection are dense
        // BF16 on the same reduction axis without expert-parallel exchange, fuse routing,
        // routed products, combine, and shared-expert down projection into `SparseExperts`.
        if let Some((up_gate, routed_down, shared_down)) =
            self.fused_products(down, local_intermediate)
            && x.dtype() == DType::Bf16
            && combined.dtype() == DType::Bf16
        {
            let mut out = x.like();
            call::<SparseExperts>(SparseExpertsArgs {
                hidden: x,
                scores: &scores,
                slots: &self.experts.slots,
                up_gate,
                down: routed_down,
                shared_gate: &shared_gate,
                shared_up: &shared_up,
                router_gate: &gate,
                shared_down,
                live: &compute::live_rows()?,
                top: self.experts.routing.top,
                renormalize: self.experts.routing.renormalize,
                experts: self.experts.routing.experts,
                first: self.experts.first,
                activation: activation::SILU,
                block: &self.experts.routing.block,
                out: &mut out,
            })?;
            return Ok(Partial::new(out, self.experts.over));
        }

        let mut routed = self.experts.forward(x, &scores)?;
        drop(scores);

        // When the shared expert's down projection is dense BF16 on the same reduction
        // axis as the routed output, fuse `silu_and_mul + down + sigmoid_gated_add` into
        // a single launch with no intermediate buffers.
        if let Some(weight) = down.dense_weight()
            && routed.over() == down.over()
            && combined.dtype() == DType::Bf16
            && weight.dtype() == DType::Bf16
            && local_intermediate.is_multiple_of(16)
            && weight.len().is_multiple_of(8)
        {
            call::<SharedExpertAdd>(SharedExpertAddArgs {
                gate: &shared_gate,
                up: &shared_up,
                router_gate: &gate,
                weight,
                target: routed.addend(),
            })?;
            return Ok(routed);
        }

        let mut hidden = Tensor::temporary(&[x.len(), local_intermediate], combined.dtype());
        call::<SiluAndMul>(SiluAndMulArgs {
            gate: &shared_gate,
            up: &shared_up,
            out: &mut hidden,
        })?;
        drop((shared_gate, shared_up));

        let update = down.forward(&hidden)?;
        drop(hidden);
        gated_sum(routed, update, &gate)
    }
}

/// `routed + sigmoid(gate) · update` of two sums: addends of one axis add before the sum's one
/// reduction (the gate every rank holds whole scales each rank's addend), sums of different axes
/// are each reduced first.
fn gated_sum(routed: Partial, update: Partial, gate: &Tensor) -> Result<Partial> {
    let (mut routed, update) = match routed.over() == update.over() {
        true => (routed, update),
        false => (
            Partial::from(routed.reduce()?),
            Partial::from(update.reduce()?),
        ),
    };

    call::<SigmoidGatedAdd>(SigmoidGatedAddArgs {
        update: update.value(),
        gate,
        target: routed.addend(),
    })?;
    Ok(routed)
}

#[cfg(test)]
mod tests {
    use super::{MoeConfig, SparseMoeConfig};

    #[test]
    fn moe_configs_accept_hf_field_aliases_and_derive_shapes() {
        let deepseek: MoeConfig = serde_json::from_value(serde_json::json!({
            "n_routed_experts": 384,
            "num_experts_per_tok": 6,
            "moe_intermediate_size": 2304
        }))
        .unwrap();
        assert_eq!(deepseek.num_experts, 384);
        let routing = deepseek.routing(5120, true, "layers.0.ffn".into());
        assert_eq!(
            (routing.experts, routing.top, routing.hidden),
            (384, 6, 5120)
        );

        let ergo: SparseMoeConfig = serde_json::from_value(serde_json::json!({
            "num_experts": 128,
            "num_experts_per_tok": 8,
            "moe_intermediate_size": 1536,
            "shared_intermediate_size": 3072
        }))
        .unwrap();
        assert_eq!(
            (
                ergo.routed.num_experts,
                ergo.routed.num_experts_per_tok,
                ergo.routed.moe_intermediate_size,
                ergo.shared_expert_intermediate_size
            ),
            (128, 8, 1536, 3072)
        );

        let qwen: SparseMoeConfig = serde_json::from_value(serde_json::json!({
            "num_experts": 256,
            "num_experts_per_tok": 8,
            "moe_intermediate_size": 512,
            "shared_expert_intermediate_size": 512
        }))
        .unwrap();
        assert_eq!(qwen.shared_expert_intermediate_size, 512);
    }
}

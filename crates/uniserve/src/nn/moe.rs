//! A mixture-of-experts block: the router's top-k over the experts, the routes sorted by
//! expert, the two grouped products over the expert stacks and each token's routes summed back.
//!
//! ```text
//! ids, weights = topk_softmax(router(x))           each token's experts and their weights
//! routed       = Σ_routes weight · down_e(act(gate_e(x)) · up_e(x))
//! ```
//!
//! A model reads its experts' stacks from the checkpoint in the arrangement the products read
//! (`[held, 2 · intermediate, hidden]`, each expert's up rows before its gate rows, and `[held,
//! hidden, intermediate]`), however the checkpoint stores them. Over a tensor-parallel group a
//! rank holds its block of every expert's intermediate width ([`DeviceMesh::expert_tensor`]), or
//! a window of whole experts when the expert axis is the tensor group's own, giving the routes
//! to the others no row: either way the ranks route the same tokens and the group sums their
//! partial outputs. Over an expert group whose ranks each hold a batch of their own
//! ([`DeviceMesh::exchanges_experts`]) a rank holds a window of the experts and the routes are
//! exchanged ([`ExpertExchange`]): each route is computed by the rank that holds its expert and
//! each token's sum comes back.

use std::ops::Range;

use super::layers::Linear;
use crate::Result;
use crate::mesh::{Axis, DeviceMesh};
use crate::ops::{
    ExpertExchange, ExpertExchangeArgs, GatherGemm, GatherGemmArgs, MoeSort, MoeSortArgs,
    MoeUnpermute, MoeUnpermuteArgs, RouteGemm, RouteGemmArgs, SigmoidGatedAdd, SigmoidGatedAddArgs,
    TopkSoftmax, TopkSoftmaxArgs, activation, call,
};
use crate::runtime::collective;
use crate::tensor::{DType, Tensor};

/// How a block routes: its experts, the experts each token takes, whether their weights are
/// renormalized to sum to one, and the block's name among the model's routed layers
/// (`layers.<i>.mlp.experts`, empty for a block outside the decoder stack), by which the base
/// keeps its expert order and counts its load.
#[derive(Clone, Debug)]
pub struct Routing {
    pub experts: usize,
    pub top: usize,
    pub renormalize: bool,
    pub block: String,
}

impl Routing {
    /// The experts this rank's slots hold, in slot order: the expert axis's window of the
    /// block's slots (`mesh`), each slot holding the expert the deployment's order places there
    /// (`moe_config.expert_order`), the checkpoint's own order when it states none. A model
    /// reads these experts' weights into its stacks, a stack's `i`-th expert the window's
    /// `i`-th slot.
    ///
    /// # Errors
    ///
    /// An order that is no permutation of the block's experts.
    pub fn held(&self, mesh: &DeviceMesh) -> Result<Vec<usize>> {
        let window = mesh.experts.range(self.experts);
        let order = match self.block.as_str() {
            "" => Vec::new(),
            block => crate::base::expert_order(block)?,
        };
        if order.is_empty() {
            return Ok(window.collect());
        }

        let mut sorted = order.clone();
        sorted.sort_unstable();
        if !sorted.iter().copied().eq(0..self.experts as u32) {
            return Err(crate::Error::new(format!(
                "the order of {} is no permutation of its {} experts",
                self.block, self.experts
            )));
        }
        Ok(order[window]
            .iter()
            .map(|expert| *expert as usize)
            .collect())
    }
}

/// A block of routed experts on one rank.
pub struct Moe {
    router: Linear,
    /// `[held, 2 · intermediate, hidden]`: each held expert's up rows, then its gate rows.
    up_gate: Tensor,
    /// `[held, hidden, intermediate]`.
    down: Tensor,
    routing: Routing,
    /// The experts this rank holds: a window of them.
    held: Range<usize>,
    /// Whether the routed output is this rank's partial sum, which the group adds.
    reduces: bool,
    /// Whether the routes are exchanged with the expert group's ranks, which hold the other
    /// windows and batches of their own.
    exchanges: bool,
}

impl Moe {
    /// The block of `router` and the expert stacks `(up_gate, down)` this rank holds, routing as
    /// `routing` states, at the rank `mesh` places: its window of the experts is the expert
    /// axis's share of them, and each expert's width is [`DeviceMesh::expert_tensor`]'s share.
    pub fn new(
        router: Linear,
        (up_gate, down): (Tensor, Tensor),
        routing: Routing,
        mesh: &DeviceMesh,
    ) -> Self {
        Self {
            held: mesh.experts.range(routing.experts),
            // A tensor group's ranks route the same tokens over their blocks or windows of the
            // experts; an expert group's ranks route their own.
            reduces: mesh.tensor.parts > 1,
            exchanges: mesh.exchanges_experts(),
            router,
            up_gate,
            down,
            routing,
        }
    }

    /// The experts' sum over `x`, `[tokens, hidden]`: `[tokens, hidden]` in `x`'s element type,
    /// summed over the group.
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let tokens = x.len();
        let top = self.routing.top;
        let scores = self.router.forward(x)?;

        let mut ids = Tensor::temporary(&[tokens, top], DType::U32);
        let mut weights = Tensor::temporary(&[tokens, top], DType::F32);
        call::<TopkSoftmax>(TopkSoftmaxArgs {
            scores: &scores,
            top,
            renormalize: self.routing.renormalize,
            block: &self.routing.block,
            ids: &mut ids,
            weights: &mut weights,
        })?;
        drop(scores);

        if self.exchanges {
            let mut routed = x.like();
            call::<ExpertExchange>(ExpertExchangeArgs {
                hidden: x,
                ids: &ids,
                weights: &weights,
                up_gate: &self.up_gate,
                down: &self.down,
                experts: self.routing.experts,
                activation: activation::SILU,
                out: &mut routed,
            })?;
            return Ok(routed);
        }

        let mut maps = Tensor::unbound();
        call::<MoeSort>(MoeSortArgs {
            ids: &ids,
            weights: &weights,
            experts: self.routing.experts,
            first: self.held.start,
            held: self.held.len(),
            maps: &mut maps,
        })?;

        let mut gated = Tensor::unbound();
        call::<GatherGemm>(GatherGemmArgs {
            hidden: x,
            up_gate: &self.up_gate,
            ids: &ids,
            maps: &maps,
            activation: activation::SILU,
            out: &mut gated,
        })?;
        let mut products = Tensor::unbound();
        call::<RouteGemm>(RouteGemmArgs {
            gated: &gated,
            down: &self.down,
            ids: &ids,
            maps: &maps,
            out: &mut products,
        })?;
        drop(gated);

        let mut routed = x.like();
        call::<MoeUnpermute>(MoeUnpermuteArgs {
            products: &products,
            maps: &maps,
            weights: &weights,
            out: &mut routed,
        })?;
        drop((products, maps, ids, weights));

        // Every rank routes the same tokens over its share of the experts: the group sums the
        // ranks' partial outputs.
        if self.reduces {
            collective::all_reduce(Axis::Tensor, &mut routed)?;
        }
        Ok(routed)
    }
}

/// Routed experts with a shared expert beside them, gated per token (Qwen's
/// `SparseMoeBlock`): `routed(x) + sigmoid(shared_expert_gate(x)) · shared_expert(x)`.
pub struct SparseMoe {
    experts: Moe,
    shared_expert: super::layers::Mlp,
    /// `[1, hidden]`: one logit a token, the shared expert's gate.
    shared_expert_gate: Linear,
}

impl SparseMoe {
    /// The block of the routed `experts`, the `shared_expert` and its gate.
    pub fn new(
        experts: Moe,
        shared_expert: super::layers::Mlp,
        shared_expert_gate: Linear,
    ) -> Self {
        Self {
            experts,
            shared_expert,
            shared_expert_gate,
        }
    }

    /// The block over `x`, `[tokens, hidden]`: `[tokens, hidden]` in `x`'s element type.
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let mut routed = self.experts.forward(x)?;

        let update = self.shared_expert.forward(x)?;
        let gate = self.shared_expert_gate.forward(x)?;
        call::<SigmoidGatedAdd>(SigmoidGatedAddArgs {
            update: &update,
            gate: &gate,
            target: &mut routed,
        })?;

        Ok(routed)
    }
}

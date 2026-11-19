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
//! rank holds its block of every expert's intermediate width; over an expert-parallel group a
//! window of the experts, giving the routes to the others no row. Either way the ranks route the
//! same tokens and the group sums their partial outputs.

use std::ops::Range;

use crate::Result;
use crate::compute::collective;
use crate::mesh::DeviceMesh;
use crate::nn::Linear;
use crate::ops::{
    GatherGemm, GatherGemmArgs, MoeSort, MoeSortArgs, MoeUnpermute, MoeUnpermuteArgs, RouteGemm,
    RouteGemmArgs, TopkSoftmax, TopkSoftmaxArgs, activation, call,
};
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
}

impl Moe {
    /// The block of `router` and the expert stacks `(up_gate, down)` this rank holds, routing as
    /// `routing` states, at the rank `mesh` places: its window of the experts is the expert
    /// axis's share of them.
    pub fn new(
        router: Linear,
        (up_gate, down): (Tensor, Tensor),
        routing: Routing,
        mesh: &DeviceMesh,
    ) -> Self {
        Self {
            held: mesh.experts.range(routing.experts),
            reduces: mesh.tensor.parts > 1 || mesh.experts.parts > 1,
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
            collective::all_reduce(&mut routed)?;
        }
        Ok(routed)
    }
}

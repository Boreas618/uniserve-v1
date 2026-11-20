//! Mixture-of-experts layers and expert weight loading helper.

use std::ops::Range;

use uniserve::Result;
use uniserve::abi;
use uniserve::checkpoint::Weights;
use uniserve::compute::collective;
use uniserve::kernel::call;
use uniserve::mesh::{Axis, DeviceMesh, Parallel};
use uniserve::tensor::{DType, Tensor};

use super::layers::{Linear, Mlp};
use crate::ops::{
    ExpertExchange, ExpertExchangeArgs, Experts, ExpertsArgs, GatherGemm, GatherGemmArgs, MoeSort,
    MoeSortArgs, MoeUnpermute, MoeUnpermuteArgs, RouteGemm, RouteGemmArgs, SigmoidGatedAdd,
    SigmoidGatedAddArgs, TopkSoftmax, TopkSoftmaxArgs, activation,
};

/// Extension trait on [`Weights`] for loading per-expert stacked MoE weights with declared shapes.
pub trait WeightsExt {
    /// Loads stacked `(up_gate, down)` tensors of shape
    /// `[slots.len(), 2 * columns.len(), hidden]` and `[slots.len(), hidden, columns.len()]`.
    ///
    /// Under `load_format = "dummy"`, routes directly through [`uniserve::checkpoint::Load`] so no
    /// checkpoint weight files are opened.
    fn experts(
        &self,
        projections: [&str; 3],
        block: (usize, &str),
        slots: Range<usize>,
        columns: Range<usize>,
        hidden: usize,
    ) -> Result<(Tensor, Tensor)>;
}

impl WeightsExt for Weights<'_> {
    fn experts(
        &self,
        projections: [&str; 3],
        (experts, block): (usize, &str),
        slots: Range<usize>,
        columns: Range<usize>,
        hidden: usize,
    ) -> Result<(Tensor, Tensor)> {
        if self.format() == "dummy" {
            let up_gate = self.at("up_gate").tensor(
                &[slots.len(), 2 * columns.len(), hidden],
                Parallel::None,
            )?;
            let down = self.at("down").tensor(
                &[slots.len(), hidden, columns.len()],
                Parallel::None,
            )?;
            return Ok((up_gate, down));
        }

        let (mut up_gate, mut down) = (Tensor::unbound(), Tensor::unbound());
        call::<Experts>(ExpertsArgs {
            list: self.path(),
            projections: &projections.join(","),
            experts,
            block,
            first: slots.start,
            held: slots.len(),
            first_column: columns.start,
            columns: columns.len(),
            hidden,
            dtype: abi::dtype_code(self.dtype()) as usize,
            up_gate: &mut up_gate,
            down: &mut down,
        })?;
        Ok((up_gate, down))
    }
}

/// How a routed block selects experts.
#[derive(Clone, Debug)]
pub struct Routing {
    pub experts: usize,
    pub top: usize,
    pub renormalize: bool,
    pub block: String,
}

impl Routing {
    /// The experts this rank's slots hold, in slot order.
    pub fn held(&self, mesh: &DeviceMesh) -> Result<Vec<usize>> {
        let window = mesh.experts.range(self.experts);
        let order = match self.block.as_str() {
            "" => Vec::new(),
            block => uniserve::base::expert_order(block)?,
        };
        if order.is_empty() {
            return Ok(window.collect());
        }

        let mut sorted = order.clone();
        sorted.sort_unstable();
        if !sorted.iter().copied().eq(0..self.experts as u32) {
            return Err(uniserve::Error::new(format!(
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
    up_gate: Tensor,
    down: Tensor,
    routing: Routing,
    held: Range<usize>,
    reduces: bool,
    exchanges: bool,
}

impl Moe {
    pub fn new(
        router: Linear,
        (up_gate, down): (Tensor, Tensor),
        routing: Routing,
        mesh: &DeviceMesh,
    ) -> Self {
        Self {
            held: mesh.experts.range(routing.experts),
            reduces: mesh.tensor.parts > 1,
            exchanges: mesh.exchanges_experts(),
            router,
            up_gate,
            down,
            routing,
        }
    }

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

        if self.reduces {
            collective::all_reduce(Axis::Tensor, &mut routed)?;
        }
        Ok(routed)
    }
}

/// Routed experts with a sigmoid-gated shared expert.
pub struct SparseMoe {
    experts: Moe,
    shared_expert: Mlp,
    shared_expert_gate: Linear,
}

impl SparseMoe {
    pub fn new(experts: Moe, shared_expert: Mlp, shared_expert_gate: Linear) -> Self {
        Self {
            experts,
            shared_expert,
            shared_expert_gate,
        }
    }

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

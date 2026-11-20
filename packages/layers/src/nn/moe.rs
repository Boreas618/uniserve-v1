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
    SigmoidGatedAddArgs, SiluAndMul, SiluAndMulArgs, SmallMoe, SmallMoeArgs, TopkSoftmax,
    TopkSoftmaxArgs, activation,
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
            let up_gate = self
                .at("up_gate")
                .tensor(&[slots.len(), 2 * columns.len(), hidden], Parallel::None)?;
            let down = self
                .at("down")
                .tensor(&[slots.len(), hidden, columns.len()], Parallel::None)?;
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

    /// Whether [`Self::forward`] sums local routed partials via a tensor-parallel `all_reduce`
    /// (as opposed to full expert exchange or single-rank execution).
    pub fn reduces_locally(&self) -> bool {
        self.reduces && !self.exchanges
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let mut routed = self.forward_partial(x)?;
        if self.reduces_locally() {
            collective::all_reduce(Axis::Tensor, &mut routed)?;
        }
        Ok(routed)
    }

    /// Computes this rank's routed expert output without performing the trailing tensor-parallel
    /// `all_reduce` (when `!self.exchanges`), so [`SparseMoe`] can fold its local shared-expert
    /// partial into `routed` and issue a single `all_reduce` per layer.
    pub fn forward_partial(&self, x: &Tensor) -> Result<Tensor> {
        let scores = self.router.forward(x)?;
        self.forward_partial_with_scores(x, &scores)
    }

    /// Computes this rank's routed expert output from precomputed router `scores` (`[tokens,
    /// experts]`, possibly strided from a fused router+gate projection), without performing the
    /// trailing tensor-parallel `all_reduce` when `!self.exchanges`.
    pub fn forward_partial_with_scores(&self, x: &Tensor, scores: &Tensor) -> Result<Tensor> {
        let tokens = x.len();
        let top = self.routing.top;

        let mut ids = Tensor::temporary(&[tokens, top], DType::U32);
        let mut weights = Tensor::temporary(&[tokens, top], DType::F32);
        call::<TopkSoftmax>(TopkSoftmaxArgs {
            scores,
            top,
            renormalize: self.routing.renormalize,
            block: &self.routing.block,
            ids: &mut ids,
            weights: &mut weights,
        })?;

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

        let down_shape = self.down.shape();
        let hidden = x.width();
        let intermediate = down_shape.get(2).copied().unwrap_or(0);
        // For tiny batches (`tokens <= 8`, e.g. BS=1 verify and BS=1..8 draft steps where each
        // active expert sees ~1 token) on BF16 dense experts, bypass MoE sort + 128-row padded
        // grouped GEMM. Above 8 tokens, multiple tokens share experts and CuTe DSL tcgen05 Tensor
        // Cores dominate.
        let fc2_smem = top * (intermediate * 2 + 8);
        if tokens > 0
            && tokens <= 8
            && x.dtype() == DType::Bf16
            && self.up_gate.dtype() == DType::Bf16
            && self.down.dtype() == DType::Bf16
            && hidden > 0
            && hidden <= 8192
            && hidden.is_multiple_of(8)
            && intermediate > 0
            && intermediate.is_multiple_of(8)
            && fc2_smem <= 48 * 1024
        {
            let mut routed = x.like();
            call::<SmallMoe>(SmallMoeArgs {
                hidden: x,
                up_gate: &self.up_gate,
                down: &self.down,
                ids: &ids,
                weights: &weights,
                first: self.held.start,
                held: self.held.len(),
                out: &mut routed,
            })?;
            drop((ids, weights));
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

        Ok(routed)
    }

    /// Number of routed experts.
    pub fn experts(&self) -> usize {
        self.routing.experts
    }
}

/// Routed experts with a sigmoid-gated shared expert.
pub struct SparseMoe {
    experts: Moe,
    gate: SparseGate,
}

enum SparseGate {
    Separate {
        shared_expert: Mlp,
        shared_gate: Linear,
    },
    Fused {
        shared_expert: Mlp,
        fused_gate: Linear,
    },
    /// Single `[experts + gate_stride + 2 * local_intermediate, hidden]` projection producing
    /// `[router_scores | shared_expert_gate (padded to 8-row alignment) | shared_gate_proj |
    /// shared_up_proj]` in one 16-byte-aligned GEMM.
    FusedWithShared {
        projection: Linear,
        gate_stride: usize,
        local_intermediate: usize,
        down: Linear,
    },
}

impl SparseMoe {
    pub fn new(experts: Moe, shared_expert: Mlp, shared_expert_gate: Linear) -> Self {
        Self {
            experts,
            gate: SparseGate::Separate {
                shared_expert,
                shared_gate: shared_expert_gate,
            },
        }
    }

    /// Constructs a [`SparseMoe`] whose router and shared-expert gate weights are concatenated
    /// into one `[experts + 1, hidden]` linear projection (`-1` GEMM per MoE layer).
    pub fn fused(experts: Moe, shared_expert: Mlp, fused_gate: Linear) -> Self {
        Self {
            experts,
            gate: SparseGate::Fused {
                shared_expert,
                fused_gate,
            },
        }
    }

    /// Constructs a [`SparseMoe`] whose router, shared-expert gate (padded to `gate_stride` rows
    /// for 16-byte Blackwell GEMM and strided-load alignment), and shared-expert `gate_proj` +
    /// `up_proj` weights are concatenated into one projection (`-2` GEMMs per MoE layer).
    pub fn fused_with_shared(
        experts: Moe,
        projection: Linear,
        gate_stride: usize,
        local_intermediate: usize,
        down: Linear,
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

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        match &self.gate {
            SparseGate::FusedWithShared {
                projection,
                gate_stride,
                local_intermediate,
                down,
            } => {
                let fuse_all_reduce = self.experts.reduces_locally() && down.reduces();
                let num_experts = self.experts.experts();
                let combined = projection.forward(x)?;
                let scores = combined.narrow(1, 0, num_experts)?;
                let gate = combined.narrow(1, num_experts, 1)?;
                let sh_base = num_experts + *gate_stride;
                let sh_gate = combined.narrow(1, sh_base, *local_intermediate)?;
                let sh_up =
                    combined.narrow(1, sh_base + *local_intermediate, *local_intermediate)?;

                let mut routed = self.experts.forward_partial_with_scores(x, &scores)?;
                if !fuse_all_reduce && self.experts.reduces_locally() {
                    collective::all_reduce(Axis::Tensor, &mut routed)?;
                }

                let mut sh_hidden =
                    Tensor::temporary(&[x.len(), *local_intermediate], combined.dtype());
                call::<SiluAndMul>(SiluAndMulArgs {
                    gate: &sh_gate,
                    up: &sh_up,
                    out: &mut sh_hidden,
                })?;
                drop((scores, sh_gate, sh_up));

                // When both routed and shared experts sum over the same tensor-parallel axis, fold
                // `sigmoid(gate) · shared_partial` into `routed_partial` locally before a single
                // `all_reduce`, eliminating 1 redundant collective per MoE layer.
                let update = if fuse_all_reduce {
                    down.forward_partial(&sh_hidden)?
                } else {
                    down.forward(&sh_hidden)?
                };
                drop(sh_hidden);

                call::<SigmoidGatedAdd>(SigmoidGatedAddArgs {
                    update: &update,
                    gate: &gate,
                    target: &mut routed,
                })?;
                drop((update, gate, combined));
                if fuse_all_reduce {
                    collective::all_reduce(Axis::Tensor, &mut routed)?;
                }
                Ok(routed)
            }
            SparseGate::Fused {
                shared_expert,
                fused_gate,
            } => {
                let fuse_all_reduce = self.experts.reduces_locally() && shared_expert.reduces();
                let num_experts = self.experts.experts();
                let combined = fused_gate.forward(x)?;
                let scores = combined.narrow(1, 0, num_experts)?;
                let gate = combined.narrow(1, num_experts, 1)?;
                let mut routed = self.experts.forward_partial_with_scores(x, &scores)?;
                if !fuse_all_reduce && self.experts.reduces_locally() {
                    collective::all_reduce(Axis::Tensor, &mut routed)?;
                }

                let update = if fuse_all_reduce {
                    shared_expert.forward_partial(x)?
                } else {
                    shared_expert.forward(x)?
                };
                call::<SigmoidGatedAdd>(SigmoidGatedAddArgs {
                    update: &update,
                    gate: &gate,
                    target: &mut routed,
                })?;
                drop((update, gate, combined));
                if fuse_all_reduce {
                    collective::all_reduce(Axis::Tensor, &mut routed)?;
                }
                Ok(routed)
            }
            SparseGate::Separate {
                shared_expert,
                shared_gate,
            } => {
                let fuse_all_reduce = self.experts.reduces_locally() && shared_expert.reduces();
                let mut routed = if fuse_all_reduce {
                    self.experts.forward_partial(x)?
                } else {
                    self.experts.forward(x)?
                };
                let gate = shared_gate.forward(x)?;

                let update = if fuse_all_reduce {
                    shared_expert.forward_partial(x)?
                } else {
                    shared_expert.forward(x)?
                };
                call::<SigmoidGatedAdd>(SigmoidGatedAddArgs {
                    update: &update,
                    gate: &gate,
                    target: &mut routed,
                })?;
                drop((update, gate));
                if fuse_all_reduce {
                    collective::all_reduce(Axis::Tensor, &mut routed)?;
                }
                Ok(routed)
            }
        }
    }
}

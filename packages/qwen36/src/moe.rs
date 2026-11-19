//! The feed-forward block of every Qwen3.6 layer: routed experts and a gated shared expert
//! beside them (Hugging Face's `Qwen3_5MoeSparseMoeBlock`).
//!
//! ```text
//! ids, weights = topk_softmax(gate(x))               top-k of the router's softmax, renormalized
//! routed       = Σ_routes weight · down_e(silu(gate_e(x)) · up_e(x))
//! out          = routed + sigmoid(shared_expert_gate(x)) · shared_expert(x)
//! ```
//!
//! The checkpoint stores a layer's experts as two stacks, `gate_up_proj` of `[experts, 2 ·
//! intermediate, hidden]` (each expert's gate rows, then its up rows) and `down_proj` of
//! `[experts, hidden, intermediate]`. The first product reads each expert's up rows before its
//! gate rows, so the stack is read with its halves in that order.
//!
//! Over a tensor-parallel group a rank holds its block of every expert's intermediate width and
//! sums its partial output over the group; over an expert axis it holds a contiguous window of
//! the experts at their whole width (`DeviceMesh::expert_tensor`): the tensor group's own ranks
//! give the routes to the others no row and sum their outputs, and an expert group's ranks
//! exchange each token's routes (`uniserve::nn::Moe`).

use std::ops::Range;

use uniserve::nn::{Linear, Mlp, Moe, Routing};
use uniserve::ops::{SigmoidGatedAdd, SigmoidGatedAddArgs};
use uniserve::prelude::*;

use crate::config::TextConfig;

/// A layer's routed experts and its shared expert, on one rank.
pub struct SparseMoe {
    experts: Moe,
    shared_expert: Mlp,
    /// `[1, hidden]`: one logit a token, the shared expert's gate.
    shared_expert_gate: Linear,
}

/// `experts` as runs of consecutive ids, in their order: the selection that reads them from a
/// stack of every expert.
fn runs(experts: &[usize]) -> Vec<Range<usize>> {
    let mut runs: Vec<Range<usize>> = Vec::new();
    for &expert in experts {
        match runs.last_mut() {
            Some(run) if run.end == expert => run.end += 1,
            _ => runs.push(expert..expert + 1),
        }
    }
    runs
}

impl SparseMoe {
    /// The block at `weights` (`<layer>.mlp`) of decoder layer `layer` named `block`, at the
    /// rank `mesh` places. `block` is empty for a block outside the decoder stack.
    pub fn new(
        config: &TextConfig,
        weights: Weights<'_>,
        mesh: &DeviceMesh,
        block: String,
    ) -> Result<Self> {
        let (experts, intermediate) = (config.num_experts, config.moe_intermediate_size);
        let (tensor, window) = (mesh.expert_tensor(), mesh.experts);
        if intermediate % tensor.parts as usize != 0 || experts % window.parts as usize != 0 {
            return Err(Error::new(format!(
                "{experts} experts of {intermediate} columns over {} tensor and {} expert ranks",
                tensor.parts, window.parts
            )));
        }

        let routing = Routing {
            experts,
            top: config.num_experts_per_tok,
            renormalize: true,
            block,
        };

        // This rank's experts in slot order, as runs of the stacks' first axis, and its block of
        // each one's columns: the up half's block, then the gate half's, along the stacked first
        // projection's rows.
        let held = runs(&routing.held(mesh)?);
        let columns = tensor.range(intermediate);
        let halves = [
            intermediate + columns.start..intermediate + columns.end,
            columns.clone(),
        ];
        let stacks = weights.at("experts");
        let up_gate = stacks
            .at("gate_up_proj")
            .select(&[(0, &held), (1, &halves)])?;
        let down = match tensor.parts {
            1 => stacks.at("down_proj").select(&[(0, &held)])?,
            _ => stacks
                .at("down_proj")
                .select(&[(0, &held), (2, &[columns])])?,
        };

        // The shared expert is split as every dense layer is, over the whole tensor group.
        let shared = match mesh.tensor.parts {
            1 => Parallel::None,
            _ => Parallel::Column(mesh.tensor),
        };
        Ok(Self {
            experts: Moe::new(
                Linear::new(weights.at("gate"), Parallel::None)?,
                (up_gate, down),
                routing,
                mesh,
            ),
            shared_expert: Mlp::new(weights.at("shared_expert"), shared)?,
            shared_expert_gate: Linear::new(weights.at("shared_expert_gate"), Parallel::None)?,
        })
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

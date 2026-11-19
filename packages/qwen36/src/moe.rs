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
//! sums its partial output over the group; over an expert-parallel group it holds a contiguous
//! window of the experts, gives the routes to the others no row, and the group sums the ranks'
//! outputs likewise.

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
        let (tensor, window) = (mesh.tensor, mesh.experts);
        if intermediate % tensor.parts as usize != 0 || experts % window.parts as usize != 0 {
            return Err(Error::new(format!(
                "{experts} experts of {intermediate} columns over {} tensor and {} expert ranks",
                tensor.parts, window.parts
            )));
        }

        // This rank's experts, and its block of each one's columns: the up half's block, then
        // the gate half's, along the stacked first projection's rows.
        let held = window.range(experts);
        let columns = tensor.range(intermediate);
        let halves = [
            intermediate + columns.start..intermediate + columns.end,
            columns.clone(),
        ];
        let stacks = weights.at("experts");
        let up_gate = stacks
            .at("gate_up_proj")
            .select(&[(0, std::slice::from_ref(&held)), (1, &halves)])?;
        let down = match tensor.parts {
            1 => stacks
                .at("down_proj")
                .select(&[(0, std::slice::from_ref(&held))])?,
            _ => stacks
                .at("down_proj")
                .select(&[(0, std::slice::from_ref(&held)), (2, &[columns])])?,
        };

        let shared = match tensor.parts {
            1 => Parallel::None,
            _ => Parallel::Column(tensor),
        };
        let routing = Routing {
            experts,
            top: config.num_experts_per_tok,
            renormalize: true,
            block,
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

//! The feed-forward block of every Qwen3.6 layer: routed experts and a gated shared expert
//! beside them (Hugging Face's `Qwen3_5MoeSparseMoeBlock`).
//!
//! ```text
//! ids, weights = topk_softmax(gate(x))               top-k of the router's softmax, renormalized
//! routed       = Σ_routes weight · down_e(silu(gate_e(x)) · up_e(x))
//! out          = routed + sigmoid(shared_expert_gate(x)) · shared_expert(x)
//! ```
//!
//! The Hugging Face checkpoint stores a layer's experts as two stacks, `gate_up_proj` of
//! `[experts, 2 · intermediate, hidden]` (each expert's gate rows, then its up rows) and
//! `down_proj` of `[experts, hidden, intermediate]`. The first product reads each expert's up rows
//! before its gate rows, so the stack is read with its halves in that order, of the held experts
//! in slot order and in the layout the routed product reads (`FusedMoe::UP_GATE`,
//! `FusedMoe::DOWN`): the base arranges the weights once as it reads them. A quantized export
//! (ModelOpt's) stores one module an expert, read in its representation by `Held::modules`.
//!
//! Over a tensor-parallel group a rank holds its block of every expert's intermediate width and
//! sums its partial output over the group; over an expert axis it holds a contiguous window of
//! the experts at their whole width (`DeviceMesh::expert_tensor`): the tensor group's own ranks
//! give the routes to the others no row and sum their outputs, and an expert group's ranks
//! exchange each token's routes (`layers::nn::Moe`).

use std::ops::Range;

use layers::nn::{Held, Linear, Moe, Routing, RowLinear, SparseMoe, Stacks, expert_runs};
use layers::ops::FusedMoe;
use layers::prelude::*;
use layers::quantization::Quantization;

use crate::config::TextConfig;

/// A layer's routed experts and its shared expert at `weights` (`<layer>.mlp`), the block
/// named `block` (empty for a block outside the decoder stack), at the rank `mesh` places.
pub fn sparse_moe(
    config: &TextConfig,
    weights: Weights<'_>,
    quantization: &Quantization,
    mesh: &DeviceMesh,
    block: String,
) -> Result<SparseMoe> {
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
        hidden: config.hidden_size,
        block,
    };

    let columns = tensor.range(intermediate);
    let width = columns.len();
    let held = routing.held(mesh, width)?;
    let stacks = weights.at("experts");
    let stacks = match stacks.at("gate_up_proj").holds()? {
        true => stacked(config, &stacks, &held, &columns)?,
        false => held.modules(
            &stacks,
            quantization,
            (experts, config.hidden_size),
            &columns,
        )?,
    };

    // Fuse the MoE router (`[experts, hidden]`), shared-expert gate padded to 8 rows (`[8, hidden]`
    // so `N` and every strided output slice stay 16-byte aligned for Blackwell `tcgen05` GEMM,
    // `topk_softmax`, and `silu_and_mul`), and shared-expert `gate_proj` + `up_proj`
    // (`[2 * local_shared, hidden]`) into a single input projection: one product over the dense
    // parts, one more for each encoded part.
    let shared_rows = mesh.tensor.range(config.shared_expert_intermediate_size);
    let local_shared = shared_rows.len();
    let gate_stride = (experts + 1).next_multiple_of(8) - experts;
    let gate_run = 0..experts;
    let shared_gate_runs: Vec<Range<usize>> = (0..gate_stride).map(|_| 0..1).collect();
    let shared_runs = std::slice::from_ref(&shared_rows);
    let shared_weights = weights.at("shared_expert");
    let fused_in = Linear::concat(
        quantization,
        config.hidden_size,
        &[
            (weights.at("gate"), std::slice::from_ref(&gate_run)),
            (weights.at("shared_expert_gate"), shared_gate_runs.as_slice()),
            (shared_weights.at("gate_proj"), shared_runs),
            (shared_weights.at("up_proj"), shared_runs),
        ],
    )?;

    // The shared expert's down projection sums over the whole tensor group.
    let shared_down = RowLinear::new(
        shared_weights.at("down_proj"),
        quantization,
        config.shared_expert_intermediate_size,
        config.hidden_size,
        mesh.tensor,
    )?;
    Ok(SparseMoe::fused_with_shared(
        Moe::new(stacks, routing, &held, mesh)?,
        fused_in,
        gate_stride,
        local_shared,
        shared_down,
    ))
}

/// The held experts' BF16 stacks from the Hugging Face checkpoint's own stacks, in the layout the
/// routed product reads them in: each expert's up rows (`intermediate..2 · intermediate` of
/// `gate_up_proj`) before its gate rows (`0..intermediate`), both of this rank's `columns`, and
/// the same columns of `down_proj`'s contraction.
fn stacked(
    config: &TextConfig,
    stacks: &Weights<'_>,
    held: &Held,
    columns: &Range<usize>,
) -> Result<Stacks> {
    let intermediate = config.moe_intermediate_size;
    let width = columns.len();
    let runs = expert_runs(held);
    let halves = [
        intermediate + columns.start..intermediate + columns.end,
        columns.clone(),
    ];
    let up_gate = stacks
        .at("gate_up_proj")
        .layout(FusedMoe::UP_GATE)
        .select(
            &[runs.len(), 2 * width, config.hidden_size],
            &[(0, runs.as_slice()), (1, halves.as_slice())],
        )?;
    let down = stacks.at("down_proj").layout(FusedMoe::DOWN).select(
        &[runs.len(), config.hidden_size, width],
        &[(0, runs.as_slice()), (2, std::slice::from_ref(columns))],
    )?;
    Ok(Stacks::Dense { up_gate, down })
}

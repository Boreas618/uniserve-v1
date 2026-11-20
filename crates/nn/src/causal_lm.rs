//! What models of the transformers layout share of their routed experts: how they are named
//! and laid out, and the configuration of the sparse mixture-of-experts block their decoder
//! layers hold.
//!
//! ## The routed experts
//!
//! A decoder layer that routes holds transformers' sparse MoE block under `mlp`: a `gate`
//! router over the module list `experts`, each expert a gated MLP of `gate_proj`, `up_proj` and
//! `down_proj`, beside an optional gated shared expert ([`MoeConfig`]). An expert
//! redistribution names a layer's experts by the module path [`expert_module`] states, and a
//! layer's slots follow the order the deployment states for it, the checkpoint's own where it
//! states none.

use crate::ExpertExchange;
use crate::error::Result;
use crate::family::{ExpertOrder, TextPlacement};
use crate::functional::Activation;
use crate::modules::{ExpertLayout, MoE, MoEConfig};

/// The path an [`ExpertOrder`] names the routed experts of decoder layer `layer` by.
pub fn expert_module(layer: u32) -> String {
    format!("layers.{layer}.mlp.experts")
}

/// The routed experts of a decoder stack: the fields of a transformers MoE configuration its
/// sparse MoE blocks read, and how the checkpoint lays its experts out.
#[derive(Clone, Debug, PartialEq)]
pub struct MoeConfig {
    /// Experts per routed layer (`num_experts`).
    pub num_experts: u32,
    /// Experts each token is routed to (`num_experts_per_tok`).
    pub num_experts_per_tok: u32,
    /// Width of one expert's intermediate projection (`moe_intermediate_size`).
    pub moe_intermediate_size: u32,
    /// Whether the selected experts' weights renormalize to one (`norm_topk_prob`).
    pub norm_topk_prob: bool,
    /// Every `decoder_sparse_step`-th layer routes when `mlp_only_layers` does not name it.
    pub decoder_sparse_step: u32,
    /// Layers that keep the dense MLP (`mlp_only_layers`).
    pub mlp_only_layers: Vec<u32>,
    /// Width of the gated shared expert every token also passes through, when the block has
    /// one (`shared_expert_intermediate_size`).
    pub shared_expert_intermediate_size: Option<u32>,
    /// How the checkpoint's architecture stores the dense experts ([`ExpertLayout`]).
    pub layout: ExpertLayout,
}

impl MoeConfig {
    /// Whether `layer` routes its tokens to experts.
    pub fn routes(&self, layer: u32) -> bool {
        !self.mlp_only_layers.contains(&layer)
            && (layer + 1).is_multiple_of(self.decoder_sparse_step)
    }

    /// The sparse MoE block of a layer of `hidden`-wide rows whose experts gate by
    /// `activation`, at the ranks `placement` states: a `gate` router over the list `experts`,
    /// each expert's `gate_proj`, `up_proj` and `down_proj`, laid out as the architecture
    /// declares ([`Self::layout`]).
    ///
    /// `stack` is the block's decoder layer in the model's own stack and the deployment's
    /// expert order: the block is named by the layer's module ([`expert_module`]), its experts
    /// held in the slots the order states for it (the checkpoint's own order where it states
    /// none). A block outside the stack, such as a drafter's, takes `None`: it is named by
    /// nothing and holds its experts in the checkpoint's order.
    pub fn block(
        &self,
        hidden: u32,
        activation: Activation,
        placement: &TextPlacement,
        stack: Option<(u32, &ExpertOrder)>,
    ) -> MoEConfig {
        let name = stack.map(|(layer, _)| expert_module(layer));
        let order = stack.and_then(|(_, order)| order.get(name.as_deref()?));

        MoEConfig {
            hidden,
            intermediate: self.moe_intermediate_size,
            experts: self.num_experts,
            top: self.num_experts_per_tok,
            activation,
            renormalize: self.norm_topk_prob,
            router: "gate",
            list: "experts",
            up: "up_proj",
            gate: "gate_proj",
            down: "down_proj",
            layout: self.layout,
            order: order
                .cloned()
                .unwrap_or_else(|| (0..self.num_experts).collect()),
            split: placement.tensor,
            tensor_experts: placement.tensor_experts,
            exchange: placement.experts,
            name,
        }
    }
}

/// The layout transformers' fused experts store a sparse MoE block's dense experts in: the
/// stacked `gate_up_proj` and `down_proj` under the module list.
pub const FUSED_EXPERTS: ExpertLayout = ExpertLayout::Stacked {
    gate_up: "gate_up_proj",
    down: "down_proj",
};

/// Runs every routed block of `blocks` for one expert step the rank holds no tokens of: what
/// a model whose layers route computes of a step of its expert group with no tokens of its own.
///
/// # Errors
///
/// What a block refuses.
pub fn join_expert_step<'a>(
    blocks: impl IntoIterator<Item = &'a MoE>,
    exchange: &ExpertExchange,
) -> Result<()> {
    for block in blocks {
        block.join_expert_step(exchange)?;
    }
    Ok(())
}

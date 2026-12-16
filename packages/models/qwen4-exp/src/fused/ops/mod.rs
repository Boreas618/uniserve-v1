//! Model-specific fused decoder layer operators for Qwen3.8 Flash Next.

mod gated_delta_moe;
mod prefill_select;
mod sparse_layer;

pub use gated_delta_moe::{
    DeltaShape, GatedDeltaMoe, GatedDeltaMoeArgs, GatedDeltaMoePack, GatedDeltaMoePackArgs,
};
pub use prefill_select::{
    PrefillIndexExpand, PrefillIndexExpandArgs, PrefillIndexPrepare, PrefillIndexPrepareArgs,
    PrefillIndexTopK, PrefillIndexTopKArgs,
};
pub use sparse_layer::{
    ExpertScales, ExpertScalesArgs, PackDenseTiles, PackDenseTilesArgs, PackStreamGates,
    PackStreamGatesArgs, SPARSE_DOWN_ROWS, SPARSE_GATE_RANK, SPARSE_HIDDEN, SPARSE_ROTARY_DIM,
    SPARSE_STREAMS, SparseLayer, SparseLayerArgs, SparseLayerAttention, SparseLayerAttentionArgs,
    SparseShape,
};

layers::operator! {
    /// A prompt step's routed experts on one rank of `ranks` (those of a
    /// [`DeltaShape`], which names the module): both NVFP4 projections of each of the ten experts
    /// `ids` routes a token of `hidden` to, read in place from the values and block scales the
    /// fused decoder layers read, whichever kind of layer holds them. Each token's routed outputs
    /// are summed with `weights` in the column order of `ids`, for the `live` active tokens.
    PackedExperts, PackedExpertsArgs = "packed_experts" {
        hidden: read,
        hidden_scale: read,
        up_gate: read,
        up_gate_scales: read,
        up_gate_scale: read,
        gated_scale: read,
        down: read,
        down_scales: read,
        down_scale: read,
        ids: read,
        weights: read,
        live: read,
        ranks: integer,
        out: write,
    }
}

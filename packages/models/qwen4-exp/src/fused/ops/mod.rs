//! Model-specific fused decoder layer operators for Qwen3.8 Flash Next.

mod gated_delta_moe;
mod sparse_layer;

pub use gated_delta_moe::{
    DeltaShape, GatedDeltaMoe, GatedDeltaMoeArgs, GatedDeltaMoePack, GatedDeltaMoePackArgs,
};
pub use sparse_layer::{
    ExpertScales, ExpertScalesArgs, PackDenseTiles, PackDenseTilesArgs, PackStreamGates,
    PackStreamGatesArgs, SPARSE_DOWN_ROWS, SPARSE_GATE_RANK, SPARSE_HIDDEN, SPARSE_STREAMS,
    SparseLayer, SparseLayerArgs, SparseLayerAttention, SparseLayerAttentionArgs, SparseShape,
};

layers::operator! {
    /// Both prefill projections read the decoder's packed values and block scales directly.
    /// Accumulate routes in column order of `ids` for the `live` active tokens.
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
        indexed: integer,
        out: write,
    }
}

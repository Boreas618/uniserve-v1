//! Model-specific fused decoder layer operators for Qwen3.8 Flash Next.

mod gated_delta_moe;
mod sparse_layer;

pub use gated_delta_moe::{
    DeltaShape, GatedDeltaMoe, GatedDeltaMoeArgs, GatedDeltaMoePack, GatedDeltaMoePackArgs,
};
pub use sparse_layer::{
    PackDenseTiles, PackDenseTilesArgs, PackExperts, PackExpertsArgs, PackStreamGates,
    PackStreamGatesArgs, SPARSE_DOWN_ROWS, SPARSE_GATE_RANK, SPARSE_HIDDEN, SPARSE_STREAMS,
    SparseLayer, SparseLayerArgs, SparseLayerAttention, SparseLayerAttentionArgs, SparseShape,
};

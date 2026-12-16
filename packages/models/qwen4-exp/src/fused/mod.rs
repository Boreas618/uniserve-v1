//! Qwen3.8 Flash Next SM10x fused decoder layers (`GatedDeltaMoeLayer`, `IndexedMoeLayer`,
//! `IndexedAttentionBlock`) and their model-specific operator definitions.

mod common;
mod gated_delta_moe;
mod indexed_moe;
pub mod ops;

pub(crate) use common::supports_capability_at_least;
pub use gated_delta_moe::{
    ExpertShape, FUSED_SPAN, FUSED_STEP_TOKENS, GatedDeltaMoeLayer, StreamShape,
};
pub use indexed_moe::{IndexedAttentionBlock, IndexedMoeLayer, IndexedShape};

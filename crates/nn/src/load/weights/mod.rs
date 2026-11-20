//! Weights: layouts, retained storage keys, loader, and module-scoped variable builder.

mod loader;
mod store;

pub(crate) use super::shards::{dim, last, numel};
pub use loader::{VarBuilder, WeightLoader, convert};
pub(crate) use loader::{extents, source_names, source_region};
pub(crate) use store::stored_bytes;
pub use store::{
    CpuWeights, MetaWeights, PartBlock, Provenance, RetainedWeights, WeightKey, WeightLayout,
    WeightSource,
};

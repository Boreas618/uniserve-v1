//! Weights: layouts, retained storage keys, loader, and module-scoped variable builder.

mod loader;
mod store;

pub use loader::{
    Runs, VarBuilder, WeightLoader, arrange, arrange_runs, canonical, canonical_runs,
    check_arrange, convert,
};
pub(crate) use store::Span;
pub use store::{
    Layout, MetaWeights, Padding, PartBlock, Provenance, Region, RetainedWeights, Rows, Tiles,
    WeightKey, WeightSource,
};

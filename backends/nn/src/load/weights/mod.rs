//! Weights: layouts, retained storage keys, loader, and module-scoped variable builder.

mod loader;
mod store;

pub use loader::{VarBuilder, WeightLoader, arrange, check_arrange, convert};
pub(crate) use store::Span;
pub use store::{
    Layout, MetaWeights, Padding, PartBlock, Provenance, RetainedWeights, Rows, Tiles, WeightKey,
    WeightSource,
};

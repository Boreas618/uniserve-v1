//! Weights: layouts, retained storage keys, loader, and module-scoped variable builder.

mod layout;
mod loader;
mod store;

pub use layout::{Runs, arrange, arrange_runs, canonical, canonical_runs, check_arrange, convert};
pub use loader::{VarBuilder, WeightLoader};
pub use store::{
    Layout, MetaWeights, Padding, PartBlock, Provenance, Region, RetainedWeights, Rows, Tiles,
    WeightKey, WeightSource,
};

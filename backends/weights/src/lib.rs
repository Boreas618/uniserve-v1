//! Checkpoint reading, adapter fusion, weight layouts, and retained weight loading.
//!
//! ## Where this crate sits
//!
//! Three layers in the compute stack: `tensor` (tensors, views, and CPU operations),
//! `ops` + `weights` (device operators/collectives/forward batches alongside checkpoint & weight
//! loading), and `packages/layers` (the single neural-network layer library).
//!
//! `weights` owns no runtime object: it never creates a CUDA context, stream, or graph. Converted
//! weights are published into retained storage through [`RetainedWeights`], exposed to callers
//! through [`WeightLoader`] (implemented by [`CheckpointLoader`]) and module-scoped [`VarBuilder`].

pub mod adapter;
pub mod checkpoint;
pub mod error;
pub mod layout;
pub mod loader;
mod reads;
mod shards;
pub mod store;

pub use adapter::{Adapter, Merge};
pub use checkpoint::{
    Checkpoint, CheckpointFile, FileIdentity, Library, PipelineIndex, Snapshot, Source, Sources,
    TensorLocation,
};
pub use error::{Error, Result};
pub use layout::{Runs, arrange, arrange_runs, canonical, canonical_runs, check_arrange, convert};
pub use loader::{CheckpointLoader, VarBuilder, WeightLoader};
pub use store::{
    Layout, MetaWeights, Padding, PartBlock, Provenance, Region, Residency, RetainedWeights, Rows,
    Tiles, WeightKey, WeightSource,
};
pub use tensor::{DType, Device, Shape, Tensor};

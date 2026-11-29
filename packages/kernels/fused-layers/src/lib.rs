//! Whole decoder-layer steps as native CUDA modules, each one operator of `layers::ops` whose
//! kernel sequences its module's stages with the runtime's GEMM between them.
//!
//! - [`qsa`]: the sparse layer ([`layers::ops::SparseLayer`]), indexed sparse attention and a
//!   sparse MoE over hyper-connected streams at four tensor-parallel ranks, and the open-time
//!   packs of its weights.

pub mod qsa;

/// Registers every kernel of the package.
pub fn register() {
    qsa::register();
}

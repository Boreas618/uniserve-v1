//! Whole decoder-layer steps as native CUDA modules over hyper-connected streams at four
//! tensor-parallel ranks, each one operator of `layers::ops`, and the open-time packs of their
//! weights.
//!
//! - `gdn`: one gated delta + routed experts layer step ([`layers::ops::GatedDeltaMoe`]) and the
//!   packing of its weights ([`layers::ops::GatedDeltaMoePack`]).
//! - [`qsa`]: the sparse layer ([`layers::ops::SparseLayer`]), indexed sparse attention and a
//!   sparse MoE, and the packs of its weights, at every rank shape of
//!   [`layers::ops::SparseShape`] (four or eight ranks).

mod gdn;
pub mod qsa;

/// Registers every kernel of the package.
pub fn register() {
    gdn::register();
    qsa::register();
}

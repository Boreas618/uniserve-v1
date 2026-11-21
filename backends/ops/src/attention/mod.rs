//! Attention over packed sequences that no context keeps: an encoder over packed rows, a
//! transformer's cross-attention onto encoded conditions ([`dense`]), and attention over the
//! blocks a sparse layout selects ([`sparse`]).
//!
//! Attention over a request's appended context is a package kernel over the context's pages
//! (`uniserve::context::pages`), which the base lends and does not compute.

pub mod dense;
pub mod sparse;

pub use dense::{DenseArgs, DenseAttention};
pub use sparse::{SparseArgs, SparseAttention};

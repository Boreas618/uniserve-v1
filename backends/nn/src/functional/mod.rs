//! The fused operators and the stateless functions: one function each, over tensors.

pub(crate) mod common;
mod linear;

pub use linear::{WeightOrder, linear};

//! Independent numerical layer and operator library for HLSE models.
//!
//! The `hlse` crate (`sdk/hlse`) holds only the core mechanism, standard interfaces, and boundary ABI. This
//! crate holds the numerical operators ([`ops`]) and neural network layers ([`nn`]) built on top
//! of `hlse`, with every layer constructor declaring its weight shapes and element types so
//! models can open under both real (`load/safetensors`) and dummy (`load/dummy`) weight loaders.

pub mod config_audit;
pub mod nn;
pub mod ops;
pub mod precision;
pub mod prelude;
pub mod quantization;
pub mod step;
pub mod vision;

//! Checkpoint reading, adapter fusion, quantization formats, and weight loading.

pub mod adapter;
pub mod checkpoint;
mod format;
mod nvfp4;
pub mod quantization;
mod shards;
pub mod var_builder;
pub mod weights;

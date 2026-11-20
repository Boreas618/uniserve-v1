//! Gated hyper-connection re-exported from [`layers::nn`].
//!
//! `Qwen4Exp` uses the shared `layers`-native [`HyperConnection`] and [`HyperStreams`]
//! directly over its `C · H` flattened multi-stream residual.

pub use layers::nn::{HyperConnection, HyperStreams};

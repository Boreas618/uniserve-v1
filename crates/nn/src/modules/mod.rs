//! The modules a model composes: structs that hold weights and compute with them.
//!
//! Each module follows the crate's conventions (crate documentation): a `Config` of the widths
//! and names its checkpoint module states, `load(config, vb)` reading its weights under the
//! builder's path, and `forward` over tensors. A module holds weights and sub-modules and
//! nothing of execution: no context, stream or buffer.
//!
//! A module of one input also implements the tensor library's [`Module`](crate::Module), so it
//! composes with `Tensor::apply`.

mod attention;
mod conv;
mod embedding;
mod head;
mod linear;
mod mlp;
mod moe;
mod norm;
mod rotary;

pub use attention::{Attention, AttentionConfig, QkNorm};
pub use embedding::{Embedding, EmbeddingConfig};
pub mod ulysses;
pub use conv::{Conv1d, Conv3d, ConvConfig, ConvTranspose1d};
pub use head::{LmHead, LmHeadConfig};
pub use linear::{Linear, LinearConfig, Parallel, QkvBias, QkvLinear, QkvLinearConfig, QkvNames};
pub use mlp::{GateUp, Mlp, MlpConfig};
pub use moe::{ExpertLayout, MoE, MoEConfig, SharedExpert, SharedExpertConfig};
pub use norm::{
    GatedRmsNorm, GatedRmsNormConfig, LayerNorm, LayerNormConfig, RmsNorm, RmsNormConfig,
};
pub use rotary::{Precision, RopeParameters, Rotary, RotaryConfig, Spectrum, Yarn};

//! Neural network layers built over [`crate::ops`] and [`hlse`].

mod attention;
mod columns;
mod diffusion;
pub mod dspark;
mod embedding;
mod experts;
mod fused;
mod gated_delta;
mod head;
mod hyper;
mod linear;
mod mlp;
mod moe;
mod mtp;
mod ngram;
mod norm;
mod pipeline;
mod quantized;
mod rotary;
pub mod ulysses;

pub use attention::{
    Attention, AttentionConfig, AttentionMetadata, Heads, Rotation, attention_context, kv_split,
};
pub use columns::{Columns, int};
pub use diffusion::{
    AdaLnBlock, AdaLnOut, DenseAttention, FeedForward, Tiles, TimestepEmbedding, VsaAttention,
};
pub use embedding::Embedding;
pub use experts::{
    Encoded, LocalExperts, Nvfp4Product, Nvfp4Stacks, Routes, StackedExpertWeights, StackedNames,
    expert_runs,
};
pub use fused::{
    AR_GRN_BT_STAGING, AR_GRN_STAGING, SymmetricBufferConfig, ar_grn_direct_publish_mode,
};
pub use gated_delta::{
    GatedDeltaConfig, GatedDeltaNet, LayerType, LinearAttentionConfig, state_dtype,
};
pub use head::{Head, distribution, sample};
pub use hyper::{HyperConnection, HyperStreams, SinkhornConfig, centred_rms_norm};
pub use linear::{Linear, Partial, RowLinear};
pub use mlp::{Mlp, UngatedMlp};
pub use moe::{ChosenRoutes, Moe, MoeConfig, Routing, Scoring, SparseMoe, SparseMoeConfig};
pub use mtp::{
    DraftStep, MtpChain, MtpConfig, MtpStep, MtpStepInputs, Pass, draft_cache, draft_context,
};
pub use ngram::{
    NgramConfig, NgramEmbedding, PleConfig, PleLayer, e4m3_lut, e4m3_to_f32, ngram_context,
    token_history,
};
pub use norm::RmsNorm;
pub use pipeline::Pipeline;
pub use quantized::{ProjectionShard, Weight};
pub use rotary::{RopeParameters, Rotary};

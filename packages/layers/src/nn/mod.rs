//! Neural network layers built over [`crate::ops`] and [`hlse`].

mod attention;
mod columns;
mod diffusion;
pub mod dspark;
mod embedding;
mod experts;
mod fused;
mod gated_delta;
mod gated_delta_moe;
mod head;
mod hyper;
mod indexed_moe;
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
    Attention, AttentionConfig, Heads, Placement, Rotation, attention_context, kv_split,
};
pub use columns::{Columns, int};
pub use diffusion::{
    AdaLnBlock, AdaLnOut, DenseAttention, FeedForward, Tiles, TimestepEmbedding, VsaAttention,
};
pub use embedding::Embedding;
pub use experts::{Encoded, Held, Nvfp4Stacks, Routes, StackedNames, Stacks, expert_runs};
pub use fused::{AR_GRN_BT_STAGING, AR_GRN_STAGING, SymmetricStaging, ar_grn_direct_publish_mode};
pub use gated_delta::{
    GatedDeltaConfig, GatedDeltaNet, LayerType, LinearAttentionConfig, state_dtype,
};
pub use gated_delta_moe::{
    ExpertShape, FUSED_SPAN, FUSED_STEP_TOKENS, GatedDeltaMoeLayer, StreamShape,
};
pub use head::{Head, distribution, sample};
pub use hyper::{HyperConnection, HyperStreams, SinkhornConfig, centred_rms_norm};
pub use indexed_moe::{IndexedAttentionBlock, IndexedMoeLayer, IndexedShape};
pub use linear::{Linear, Partial, RowLinear};
pub use mlp::{Mlp, UngatedMlp};
pub use moe::{ChosenRoutes, Moe, MoeConfig, Routing, Scoring, SparseMoe, SparseMoeConfig};
pub use mtp::{DraftStep, MtpChain, MtpConfig, MtpStep, Pass, draft_cache, draft_context};
pub use ngram::{
    NgramConfig, NgramEmbedding, PleConfig, PleLayer, e4m3_lut, e4m3_to_f32, ngram_context,
    token_history,
};
pub use norm::RmsNorm;
pub use pipeline::Pipeline;
pub use quantized::{Share, Weight};
pub use rotary::{RopeParameters, Rotary};

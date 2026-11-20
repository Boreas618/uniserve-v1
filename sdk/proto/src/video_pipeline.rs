//! Video pipeline wire types shared by `proto`, `nn`, `engine`, and `testkit`.
//!
//! Owned by [`uniserve::video`] so both native hosts and `wasm32` model packages share one
//! authoritative wire schema; re-exported here for callers of `proto::video`.

pub use uniserve::video::{
    AudioFormat, Block, Clip, Component, ConditionBounds, ConditionMediaKind, ConditionPiece,
    ConditionShape, Description, EncoderLayout, Encoding, Extent, LatentShape, Layout,
    LayoutCapacity, METHODS, MediaFormat, Partition, PatchFormat, Phase, Pipeline, PixelNorm,
    Precision, Product, ProductSpec, RequestKind, Splice, Step, VideoRequest, VisionTokens, method,
};

//! Shared video frame-clip, resolution, and media-resampling helpers for MiniMax-H3 request
//! processing.

pub mod frames;
pub mod media;
pub mod resolution;

pub use uniserve::video_processor::{
    ConditionInput, InputError, Length, Reference, ReferenceKind, VideoInput, VideoSpec,
};

//! Request processing: what a model family supplies to turn public API requests into engine
//! requests.
//!
//! The daemon turns public API requests into engine requests. What it does for every model is
//! shared: it fetches and probes media, tokenizes, publishes condition media, and schedules. What
//! depends on the model is the model family's, and it reaches the daemon through these interfaces:
//!
//! - a family states how its checkpoints declare it and what it serves ([`Family`], [`Serving`]);
//!   the numerical family its model crate exports (`nn::family::Family`) holds that value beside
//!   what execution loads;
//! - a chat family's profile names the output formats its checkpoints write, each named for the
//!   format and not for a model, and, when it takes images, the processor that sizes their
//!   blocks ([`ChatProfile`], [`ReasoningFormat`], [`ToolCallFormat`], [`ImageFamily`]);
//! - a video family binds a [`VideoProcessor`] once its workers described the placed denoiser
//!   ([`VideoFamily::bind`]); the processor validates a model-agnostic request ([`VideoSpec`])
//!   and processes it into the engine's input ([`VideoInput`]).
//!
//! The crate supplies shared chat-template, reasoning/tool-call parser, and video/image
//! preprocessing primitives used by model-specific `Processor` packages (`packages/processors`)
//! registered by checkpoint architecture. It carries no hardcoded family list deciding which
//! checkpoints are served.
//!
//! The family-neutral rules a video request is processed with are stated here once, each
//! parameterized by values the family states: the frame rule ([`FrameClips`]), the resolution rule
//! ([`ResolutionRule`]), the cover crop ([`cover_crop`]) and the resampled length of a track
//! ([`resampled_len`]).
//!
//! As in the reference serving systems, a family's own request preprocessing is a stage beside its
//! model's numerics rather than part of them, and lives here with the request facts it states once:
//! [`qwen`] (the Qwen families' chat profiles), [`qwen_vl`] (the Qwen-VL image and video processor
//! rules) and [`minimax_h3`] (MiniMax-H3's request rules, conditioner prompt and processor). The
//! model crates read those facts from here.

pub mod chat;
mod family;
mod image;
pub mod minimax_h3;
pub mod output;
pub mod processor;
pub mod protocol;
pub mod qwen;
pub mod qwen_vl;
mod serving;
#[cfg(test)]
mod testing;
mod video;
mod vocabulary;

pub use family::{Family, Registry, RegistryError, ResolveError, RootFile};
pub use image::{ImageBlock, ImageFamily, ImagePatches, ImageProcessor};
pub use serving::{
    ChatCheckpoint, ChatProfile, ChatTemplate, ReasoningFormat, Serving, ToolCallFormat,
};
pub use video::frames::{ClipSpan, FrameClips, requested_frames};
pub use video::media::{
    AudioMetadata, FrameRate, ImageMetadata, MediaMetadata, VideoMetadata, resampled_len,
};
pub use video::resolution::{CoverCrop, ResolutionError, ResolutionRule, cover_crop};
pub use video::{
    BasePin, ConditionInput, InputError, Length, Reference, ReferenceKind, VideoBinding,
    VideoFamily, VideoInput, VideoProcessor, VideoSpec,
};
pub use vocabulary::{Vocabulary, VocabularyError};

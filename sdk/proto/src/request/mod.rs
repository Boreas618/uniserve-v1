//! The request vocabulary: what a daemon submits to an engine process and
//! the events it receives back.
//!
//! These are the values both ends work with: the daemon builds and checks
//! requests with them before submitting, the engine schedules them, and the
//! engine's interface with its workers (`ipc`) carries the sampling values on
//! to the ranks. Between a daemon and an engine process they travel as the
//! request interface's Protobuf messages.

mod convert;
mod dtype;
mod event;
mod generation;
mod sampling;
mod spec;
mod values;

use serde::{Deserialize, Serialize};

pub use crate::media::ArtifactMedia;
pub use convert::WireError;
pub use dtype::ModelDtype;
pub use event::{
    ArtifactEvent, ConditionExtent, DiffusionRequest, DiffusionRequestError, EncoderInputs, Event,
    FinishReason, Lend, MediaKind, MigrationCause, PositionLogprobs, RejectionKind, StopReason,
    Trajectory,
};
pub use generation::{
    CachePolicy, CacheResume, GenerationFeatures, GenerationLimits, GenerationRequest,
    GenerationRequestError, GenerationResourceError, ImageEncoderInput, ImageInput,
    MultimodalInputs,
};
pub use sampling::{SamplingParams, SamplingParamsError};
pub use spec::{PrefixCacheDtype, StandbyStorage};
pub use values::{DiffusionSamplingParams, ImageEncoder, RequestId, TokenLogprob};

/// Immutable request payload selected before it enters the engine.
///
/// The engine serves each kind on the workers whose capabilities cover it and
/// refuses one they cannot serve.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Request {
    /// Token generation: autoregressive text. Boxed, as each kind is hundreds of bytes and the
    /// request moves through channels and queues.
    Generation(Box<GenerationRequest>),
    /// Video diffusion, boxed as a generation request is.
    Diffusion(Box<DiffusionRequest>),
}

impl From<GenerationRequest> for Request {
    /// Wraps a token generation request in the shared request enum.
    fn from(request: GenerationRequest) -> Self {
        Self::Generation(Box::new(request))
    }
}

impl Request {
    /// Returns the request's trace id, which its spans name; zero for a request nothing traces.
    pub fn trace(&self) -> u64 {
        match self {
            Self::Generation(request) => request.trace,
            Self::Diffusion(request) => request.trace,
        }
    }

    /// Returns the request identifier.
    pub fn request_id(&self) -> RequestId {
        match self {
            Self::Generation(request) => request.request_id,
            Self::Diffusion(request) => request.request_id,
        }
    }

    /// Returns the scheduling priority.
    pub fn priority(&self) -> i32 {
        match self {
            Self::Generation(request) => request.priority,
            Self::Diffusion(request) => request.priority,
        }
    }
}

// Makes `super::common` resolve inside the generated `wire` module.
use crate::common;

/// The messages of the request interface (`request.proto`).
#[allow(clippy::all, reason = "code generated from the schema")]
pub mod wire {
    include!(concat!(env!("OUT_DIR"), "/uniserve.request.rs"));
    pub use crate::common::{GraphOptions, PositionLogprobs, TokenLogprob, VersionRefusal};
}

/// A worker group's prefix cache index, as the process interface carries it too
/// (`process::Drained`, `process::Inherit`).
pub use wire::GroupIndex;

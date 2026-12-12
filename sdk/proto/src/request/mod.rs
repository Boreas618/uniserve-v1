//! The request vocabulary: what a daemon submits to an engine process and
//! the events it receives back.
//!
//! These are the values both ends work with: the daemon builds and checks
//! requests with them before submitting, the engine schedules them, and the
//! engine's interface with its workers (`ipc`) carries the sampling values on
//! to the ranks. Between a daemon and an engine process they travel as the
//! request interface's Protobuf messages.

mod convert;
mod diffusion;
mod dtype;
mod event;
mod generation;
mod job;
mod sampling;
mod spec;
mod values;

use serde::{Deserialize, Serialize};

pub use crate::media::ArtifactMedia;
pub use convert::WireError;
pub use diffusion::{MediaRequest, MediaRequestError};
pub use dtype::ModelDtype;
pub use event::{
    ArtifactEvent, Elapsed, Event, FinishReason, Lend, MediaKind, MigrationCause, PositionLogprobs,
    RejectionKind, StopReason,
};
pub use generation::{
    CachePolicy, CacheResume, GenerationFeatures, GenerationLimits, GenerationRequest,
    GenerationRequestError, GenerationResourceError, ImageEncoderInput, ImageInput,
    MAX_REQUEST_EXTRAS, MAX_REQUEST_EXTRAS_BYTES, MultimodalInputs, validate_extras,
};
pub use sampling::{SamplingParams, SamplingParamsError};
pub use spec::{PrefixCacheDtype, StandbyStorage};
pub use values::{ImageEncoder, RequestId, TokenLogprob};

/// Immutable request payload admitted into the engine.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Request {
    /// A token generation request: text, or text with input images.
    Generation(Box<GenerationRequest>),
    /// A media generation request: a video and its soundtrack, from a prompt and conditions.
    Media(Box<MediaRequest>),
}

impl From<GenerationRequest> for Request {
    /// Wraps a generation request in the shared request enum.
    fn from(request: GenerationRequest) -> Self {
        Self::Generation(Box::new(request))
    }
}

impl From<MediaRequest> for Request {
    /// Wraps a media request in the shared request enum.
    fn from(request: MediaRequest) -> Self {
        Self::Media(Box::new(request))
    }
}

impl Request {
    /// Returns the request's trace id, which its spans name; zero for a request nothing traces.
    pub fn trace(&self) -> u64 {
        match self {
            Self::Generation(request) => request.trace,
            Self::Media(request) => request.trace,
        }
    }

    /// Returns the request identifier.
    pub fn request_id(&self) -> RequestId {
        match self {
            Self::Generation(request) => request.request_id,
            Self::Media(request) => request.request_id,
        }
    }

    /// Sets the request identifier, which the engine that admits a request gives it.
    pub fn set_request_id(&mut self, id: RequestId) {
        match self {
            Self::Generation(request) => request.request_id = id,
            Self::Media(request) => request.request_id = id,
        }
    }

    /// Returns the scheduling priority.
    pub fn priority(&self) -> i32 {
        match self {
            Self::Generation(request) => request.priority,
            Self::Media(request) => request.priority,
        }
    }

    /// The request's cache policy: its partition, and what a continuation's previous life
    /// computed.
    pub fn cache(&self) -> &CachePolicy {
        match self {
            Self::Generation(request) => &request.cache,
            Self::Media(request) => &request.cache,
        }
    }

    /// The request's cache policy, to change.
    pub fn cache_mut(&mut self) -> &mut CachePolicy {
        match self {
            Self::Generation(request) => &mut request.cache,
            Self::Media(request) => &mut request.cache,
        }
    }

    /// The conditions whose containers travel with the request, in condition order: none for a
    /// token request.
    pub fn conditions(&self) -> usize {
        match self {
            Self::Generation(_) => 0,
            Self::Media(request) => request.media.conditions.len(),
        }
    }
}

// Makes `super::common` resolve inside the generated `wire` module.
use crate::common;

/// The messages of the request interface (`request.proto`).
#[allow(clippy::all, reason = "code generated from the schema")]
pub mod wire {
    include!(concat!(env!("OUT_DIR"), "/hlse.request.rs"));
    pub use crate::common::{
        Fault, FaultKind, GraphOptions, PositionLogprobs, TokenLogprob, VersionRefusal,
    };
}

impl wire::PrecopySource {
    /// Assigns each source to one of the schedulers sharing its storage server.
    /// Consecutive owners cycle through all targets. The session offsets independent
    /// owner sequences, and neither a departing owner nor a later arrival moves a source.
    pub fn target(&self, targets: &[u32]) -> Option<u32> {
        let count = u64::try_from(targets.len()).ok()?;
        let position = self.owner.checked_rem(count)?;
        let index = (position + u64::from(self.session)) % count;
        targets.get(usize::try_from(index).ok()?).copied()
    }
}

/// A worker group's prefix cache index, as the process interface carries it too
/// (`process::Drained`, `process::Inherit`).
pub use wire::GroupIndex;

/// Encodes a [`storage::key::CacheKeyScope`] into its request-interface wire representation.
#[must_use]
pub fn cache_scope_to_wire(scope: &storage::key::CacheKeyScope) -> wire::CacheKeyScope {
    wire::CacheKeyScope {
        computation: scope.computation.to_vec(),
        block_size: scope.block_size,
        contexts: scope
            .contexts
            .iter()
            .map(|decl| wire::CacheContextDecl {
                overwrite: decl.overwrite,
                window: decl.window,
            })
            .collect(),
    }
}

/// Decodes a request-interface [`wire::CacheKeyScope`] into [`storage::key::CacheKeyScope`],
/// returning `None` if `computation` is not 32 bytes or `block_size == 0`.
#[must_use]
pub fn cache_scope_from_wire(scope: &wire::CacheKeyScope) -> Option<storage::key::CacheKeyScope> {
    let computation: [u8; 32] = scope.computation.as_slice().try_into().ok()?;
    if scope.block_size == 0 {
        return None;
    }
    Some(storage::key::CacheKeyScope {
        computation,
        block_size: scope.block_size,
        contexts: scope
            .contexts
            .iter()
            .map(|decl| storage::key::CacheContextDecl {
                overwrite: decl.overwrite,
                window: decl.window,
            })
            .collect(),
    })
}

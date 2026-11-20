//! The API's errors, the request's identity and trace, the job store of background requests
//! and the body of a job's video download.
//!
//! Every endpoint is a handler (`crate::api::handlers`), the OpenAI ones the built-in package
//! `openai`'s. Every failure the base responds itself is the error document of [`ApiError`].

pub mod error;
pub mod run;
pub mod video_jobs;

pub use error::{ApiError, Result};

/// The request's base ID, which the HTTP layer resolves and inserts into the
/// request extensions before a route handler runs.
///
/// A handler states it in its responses (`chatcmpl-`, by the built-in chat endpoint), a video
/// route prefixes it (`vid-`), and the base names the request by it in logs. As in vLLM, the ID need
/// not be unique: the engine identifies each request by its own identifier.
#[derive(Clone, Debug)]
pub struct RequestId(pub String);

/// The request's trace id, which the HTTP layer gives every request it receives and inserts into
/// the request extensions beside its [`RequestId`]: the id every span of the request names,
/// in this daemon and in the engine and Storage Server that serve it (`docs/profiling.md`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Trace(pub u64);

/// Rejects a request whose model name is not the served model name.
///
/// `model` is the resolved model name the caller extracted from its own
/// request shape. The comparison is exact, and a mismatch is reported as
/// [`ApiError::ModelNotFound`] (HTTP 404).
pub fn check_model_served(model: &str, served_model_name: &str) -> Result<()> {
    if model != served_model_name {
        return Err(ApiError::model_not_found(model));
    }
    Ok(())
}

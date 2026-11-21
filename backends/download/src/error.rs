//! Errors returned by the checkpoint download subprocess backend.

use std::path::PathBuf;

use thiserror::Error;

/// Failure while resolving or downloading a checkpoint.
#[derive(Debug, Error)]
pub enum Error {
    #[error("I/O error at `{path}`: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("failed to resolve `{model}` on the Hugging Face Hub: {message}")]
    Remote { model: String, message: String },
    #[error(
        "the Hugging Face cache holds no complete snapshot of `{asset}` ({}), and HF_HUB_OFFLINE \
         forbids downloading it",
        path.display()
    )]
    NotCached { asset: String, path: PathBuf },
    #[error("invalid checkpoint request: {0}")]
    Invalid(String),
    #[error("no checkpoint source is registered for `{scheme}://` (locator `{locator}`)")]
    UnsupportedSource { scheme: String, locator: String },
    #[error("subprocess protocol error: {0}")]
    Protocol(String),
}

/// Result alias for download operations.
pub type Result<T> = std::result::Result<T, Error>;

impl Error {
    /// Constructs an [`Error::Invalid`] with a descriptive message.
    pub fn invalid(message: impl Into<String>) -> Self {
        Self::Invalid(message.into())
    }
}

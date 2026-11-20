//! Errors returned by the download subprocess backend.

use std::path::PathBuf;

use thiserror::Error;

/// Failure while resolving a checkpoint snapshot or fetching remote media.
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
        "the Hugging Face cache holds no snapshot of `{asset}` ({}), and HF_HUB_OFFLINE forbids \
         downloading it",
        path.display()
    )]
    NotCached { asset: String, path: PathBuf },
    #[error("invalid download request: {0}")]
    Invalid(String),
    #[error("refused fetch to non-public address")]
    NonPublicAddress,
    #[error("refused redirect to non-public address")]
    NonPublicRedirect,
    #[error("HTTP transport error: {0}")]
    Transport(String),
    #[error("HTTP status {0}")]
    Status(u16),
    #[error("response exceeded maximum size of {0} bytes")]
    TooLarge(usize),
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

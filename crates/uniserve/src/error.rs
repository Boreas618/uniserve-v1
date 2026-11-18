//! The error of a package's call.

use std::fmt;

use serde::{Deserialize, Serialize};

/// Why a call of a package, or a call it made to the base, failed. It crosses the module
/// boundary as its message.
#[derive(Debug, Serialize, Deserialize)]
#[serde(transparent)]
pub struct Error {
    message: String,
}

impl Error {
    /// An error that states `message`.
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }
}

impl fmt::Display for Error {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.message)
    }
}

impl std::error::Error for Error {}

/// The result of a package's call.
pub type Result<T> = std::result::Result<T, Error>;

impl From<serde_json::Error> for Error {
    fn from(error: serde_json::Error) -> Self {
        Error::new(error.to_string())
    }
}

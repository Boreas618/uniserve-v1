//! Subprocess backend for checkpoint resolution, Hugging Face Hub downloads, and `http(s)` media
//! fetches.
//!
//! Checkpoint resolution, Hugging Face Hub downloads and the fetches of the `http(s)` media video
//! requests name ([`media`]) run in a dedicated child process (`hlse-download`) over a typed
//! [`service::Connection`] socketpair so the daemon stays free of HTTP clients.

pub mod error;
pub mod hub;
pub mod media;
pub mod protocol;

pub use error::{Error, Result};
pub use hub::{Hub, HubAsset, HubSettings, Snapshot};
pub use protocol::Service;

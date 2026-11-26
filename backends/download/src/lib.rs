//! Subprocess backend and pluggable sources for checkpoint resolution and downloads.
//!
//! Checkpoint resolution, Hugging Face Hub downloads and the fetches of the `http(s)` media video
//! requests name ([`media`]) run in a dedicated child process (`evoserve-download`) over a typed
//! [`service::Connection`] socketpair so the daemon stays free of `hf-hub` and HTTP clients.

pub mod error;
pub mod hub;
pub mod media;
pub mod protocol;
pub mod source;

pub use error::{Error, Result};
pub use hub::{Hub, HubAsset, HubSettings, Snapshot};
pub use protocol::Service;
pub use source::{
    CheckpointResolver, CheckpointSource, HubSource, LocalSource, ResolvedCheckpoint,
};

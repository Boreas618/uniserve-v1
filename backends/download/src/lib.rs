//! Subprocess backend and pluggable sources for checkpoint resolution and downloads.
//!
//! Per the architecture documentation and §8 (C6), checkpoint resolution and Hugging Face Hub downloads run
//! in a dedicated child process (`uniserve-download`) over a typed [`service::Connection`]
//! socketpair so the daemon stays free of `hf-hub` and HTTP clients.

pub mod error;
pub mod hub;
pub mod protocol;
pub mod source;

pub use error::{Error, Result};
pub use hub::{Hub, HubAsset, HubSettings, Snapshot};
pub use protocol::{Client, Request, Response, Service};
pub use source::{
    CheckpointResolver, CheckpointSource, HubSource, LocalSource, ResolvedCheckpoint,
};

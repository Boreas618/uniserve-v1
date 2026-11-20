//! Subprocess backend for checkpoint downloads (`hf-hub`) and remote HTTP fetches (`reqwest`).
//!
//! Per `specs/core.md` §2.3 and §8 (C6), Hugging Face Hub downloads and HTTP media fetching run in
//! a dedicated child process (`uniserve-download`) so the daemon stays free of `hf-hub` and
//! `reqwest`.

pub mod error;
pub mod fetch;
pub mod hub;
pub mod protocol;

pub use error::{Error, Result};
pub use fetch::{FetchPolicy, Fetched, fetch_url, is_public_address};
pub use hub::{Hub, HubAsset, HubSettings, Snapshot};
pub use protocol::{Client, Request, Response};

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
pub use hub::{Hub, HubAsset, HubSettings, RetryConfig, Snapshot};
pub use protocol::Service;

/// `User-Agent` header sent by every HTTP client in this crate.
pub(crate) const USER_AGENT: &str = concat!("hlse-download/", env!("CARGO_PKG_VERSION"));

/// Monotonic byte/stage progress counter shared between an in-flight download or media fetch and
/// the protocol heartbeat loop.
///
/// The helper emits [`service::download::Response::Resolving`] on a heartbeat tick only when this
/// counter has advanced since the previous tick, so actively transferring large checkpoints stay
/// alive indefinitely while genuinely stalled transfers trigger the client's silence detector.
#[derive(Clone, Debug, Default)]
pub(crate) struct Progress(std::sync::Arc<std::sync::atomic::AtomicU64>);

impl Progress {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// Records `bytes` of forward I/O or verification progress (minimum increment of 1).
    #[inline]
    pub(crate) fn advance(&self, bytes: u64) {
        self.0
            .fetch_add(bytes.max(1), std::sync::atomic::Ordering::Release);
    }

    /// Reads the current monotonic progress count.
    #[inline]
    pub(crate) fn load(&self) -> u64 {
        self.0.load(std::sync::atomic::Ordering::Acquire)
    }
}

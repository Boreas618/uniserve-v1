//! WebAssembly controller library: closed-loop serving option controllers and update judges.
//!
//! - [`trial`]: built-in update trial controller judging serving trials against [`trial::Thresholds`].
//! - [`chunk`]: prefill chunk size controller balancing TTFT and TPOT targets.
//! - [`layout`]: parallel layout controller selecting tensor/data parallel sizes by concurrency.
//! - [`agreement`]: update token agreement probe comparing candidate and reference outputs.

pub mod agreement;
pub mod chunk;
pub mod layout;
pub mod trial;

pub use agreement::TokenAgreement;
pub use chunk::Chunk;
pub use layout::Parallelism;
pub use trial::TrialJudge;

/// Finest bucket resolution of the leader daemon's observation store (one-second buckets,
/// `docs/admin.md`). Controllers clamp their sampling period to at least one bucket so each
/// window reads at least one complete bucket.
pub(crate) const MIN_OBSERVATION_BUCKET: hlse::time::Duration = hlse::time::secs(1);

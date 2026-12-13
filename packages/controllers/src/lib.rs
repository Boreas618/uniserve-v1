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

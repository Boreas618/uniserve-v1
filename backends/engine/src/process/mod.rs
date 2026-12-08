//! A node's main process for one epoch, organized into five subdomains:
//!
//! - [`control`]: event loop (`MainProcess`), typed background job lanes, lifecycle rules, daemon
//!   connections, and reports/metrics.
//! - [`ingress`]: request streams, wasm protocol handlers, replica routing, outbound egress relay,
//!   and chat/video formatting.
//! - [`topology`]: epoch startup (`Engine`), rank loading, device weight/KV memory binding, graph
//!   bucket shapes, and meta-device placement description.
//! - [`updates`]: generation, program, epoch, and memory-reclaim update orchestration, wasm
//!   controllers, and candidate verification.
//! - [`sanitizer`]: on-demand colocated sanitizer, `ReplayBuffer`, `NumericGate`, `PoisonPool`,
//!   and latency-backed jitter pacing.

pub(crate) mod control;
pub(crate) mod ingress;
pub(crate) mod sanitizer;
pub(crate) mod topology;
pub(crate) mod updates;

pub use control::daemon::connect;
pub(crate) use control::state_shared_memory;
pub use control::{Failed, Start, run, run_host, serve};
pub(crate) use sanitizer::run_sanitizer_worker;
pub use topology::describe::describe;
pub use topology::start::Engine;

#[cfg(test)]
mod tests;

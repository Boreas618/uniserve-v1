//! WebAssembly probe library: built-in request and step probes plus optional kernel timing.
//!
//! - [`request`]: built-in request latency, queue, inference, and token count histograms/counters
//!   attached to `Handler::respond` under vLLM's metric names.
//! - [`step`]: built-in batch token count histogram attached to `Runner::run`.
//! - [`latency`]: optional standalone probe registration combining request latency with per-kernel
//!   device timing (`KernelTime`).

pub mod latency;
pub mod request;
pub mod step;

pub use latency::KernelTime;
pub use request::{Latency, Requests};
pub use step::Steps;

/// Registers the built-in step and request probes (`steps`, `latency`, `requests`).
pub fn register_builtins() {
    step::register();
    request::register();
}

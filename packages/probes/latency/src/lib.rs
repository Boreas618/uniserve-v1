//! Probes of the request path: time to first token, time per output token, the queue's length,
//! and the device time of every kernel.
//!
//! - `latency` attaches to the handler's `respond`: each write of tokens is one observation,
//!   the request's first measured from its arrival and every later one from the write before
//!   it. It is the base's own request probe of that key, [`request_probes::Latency`].
//! - `queue_length` attaches to the schedule's `pick`: the queue it was called with. It is the
//!   base's own step probe of that key, [`step_probes::QueueLength`].
//! - `kernel_time` attaches to every kernel: the base captures the graphs again with the
//!   `range_marker` operator's stamp around each launch, and every replay times them on the
//!   device.
//!
//! Register this standalone probe package in a deployment's `main` via [`register`].

use evoserve::prelude::*;

/// The built-in `latency` probe ([`request_probes::Latency`]), registered here at its key.
pub use request_probes::Latency;
/// The built-in `queue_length` probe ([`step_probes::QueueLength`]), registered here at its key.
pub use step_probes::QueueLength;

/// Attached to every kernel: the base recaptures the graphs with a timestamp around each.
pub struct KernelTime;

impl Probe for KernelTime {
    fn enabled(&self, function: &Function) -> bool {
        function.is_kernel()
    }

    fn on_close(&mut self, span: &Span) {
        let kernel = span.function();

        histogram!("kernel_seconds", "kernel" => kernel.name()).record(span.duration());
    }
}

/// Attaches the three probes.
pub fn register() {
    register::probe("latency", Latency);
    register::probe("queue_length", QueueLength);
    register::probe("kernel_time", KernelTime);
}

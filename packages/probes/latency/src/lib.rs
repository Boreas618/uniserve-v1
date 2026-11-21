//! Probes of the request path: time to first token, time per output token, the queue's length,
//! and the device time of every kernel.
//!
//! - `latency` attaches to the handler's `respond`: each write of tokens is one observation,
//!   the request's first measured from its arrival and every later one from the write before
//!   it. At the key of the base's own request probe, it covers it.
//! - `queue_length` attaches to the schedule's `pick`: the queue it was called with. At the key
//!   of the base's own step probe, it covers it.
//! - `kernel_time` attaches to every kernel: the base captures the graphs again with the
//!   `range_marker` operator's stamp around each launch, and every replay times them on the
//!   device.
//!
//! Register this standalone probe package in a deployment's `main` via [`register`].

use evoserve::prelude::*;

/// Attached to the handler's `respond`: each write of tokens is one observation.
pub struct Latency;

impl Probe for Latency {
    fn enabled(&self, function: &Function) -> bool {
        function.is("Handler::respond")
    }

    fn on_close(&mut self, span: &Span) {
        let tokens = span.tokens().len() as u32;
        if tokens == 0 {
            return;
        }
        let request = span.request();

        // The write of the request's first tokens is measured from its arrival, every later
        // one from the write before it.
        let (name, since) = match request.generated() == tokens {
            true => ("time_to_first_token_seconds", request.arrived_at()),
            false => ("inter_token_latency_seconds", request.emitted_at()),
        };

        histogram!(name).record(span.end() - since);
    }
}

/// Attached to the schedule's `pick`: the queue it was called with.
pub struct QueueLength;

impl Probe for QueueLength {
    fn enabled(&self, function: &Function) -> bool {
        function.is("Schedule::pick")
    }

    fn on_close(&mut self, span: &Span) {
        let queue = span.queue();

        gauge!("num_requests_waiting").set(queue.waiting().count());
        gauge!("num_requests_running").set(queue.running().count());
    }
}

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

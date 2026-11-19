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

use uniserve::prelude::*;

/// Attached to the handler's `respond`: each write of tokens is one observation.
struct Latency;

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
struct QueueLength;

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
struct KernelTime;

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

#[cfg(test)]
mod tests {
    use registry::{Budget, Closed, Kind, Runtime, Sample, Unread};
    use uniserve::probe::Function;

    #[test]
    fn each_kernel_s_device_time_is_a_histogram_labelled_by_the_kernel() {
        let functions = [
            Function::new("Handler::respond", false),
            Function::new("Schedule::pick", false),
            registry::kernel_function("gemm"),
        ];
        let mut probes = Runtime::new(
            &[super::register],
            None,
            &functions,
            || Box::new(Unread),
            Budget::MODEL,
        )
        .expect("the probes attach");

        // Every function the three probes name is attached.
        assert_eq!(
            probes.probes().functions().collect::<Vec<_>>(),
            ["Handler::respond", "Schedule::pick", "kernel::gemm"]
        );

        probes
            .close(Closed::new(
                registry::kernel_function("gemm"),
                1_000,
                1_000 + 250_000,
                9,
            ))
            .expect("closes");
        assert_eq!(
            probes.take(),
            [Sample {
                kind: Kind::Histogram,
                name: "kernel_seconds".to_owned(),
                labels: vec![("kernel".to_owned(), "kernel::gemm".to_owned())],
                value: 250e-6,
            }]
        );
    }
}

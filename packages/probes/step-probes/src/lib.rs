//! The base's step probes: built in and always attached, to interface
//! functions alone, which the base observes by reading its clock, so nothing is rewritten and no
//! graph changes.
//!
//! The metrics take vLLM's names (`vllm/v1/metrics/loggers.py`, without the `vllm:` prefix):
//!
//! | Probe | Function | Metric | Type | Observation |
//! | --- | --- | --- | --- | --- |
//! | `queue_length` | `Schedule::pick` | `num_requests_running`, `num_requests_waiting` | gauge | The queue the step's schedule read |
//! | `steps` | `Runner::run` | `iteration_tokens_total` | histogram | The tokens of each batch a step ran |
//!
//! A deployment's package registered at `queue_length` or `steps` covers the built-in one, as at
//! every key.

use evoserve::prelude::*;

/// The running and waiting requests of every step.
pub struct QueueLength;

impl Probe for QueueLength {
    fn enabled(&self, function: &Function) -> bool {
        function.is("Schedule::pick")
    }

    fn on_close(&mut self, span: &Span) {
        let queue = span.queue();

        gauge!("num_requests_running").set(queue.running().count());
        gauge!("num_requests_waiting").set(queue.waiting().count());
    }
}

/// The tokens of every batch.
pub struct Steps;

impl Probe for Steps {
    fn enabled(&self, function: &Function) -> bool {
        function.is("Runner::run")
    }

    fn on_close(&mut self, span: &Span) {
        histogram!("iteration_tokens_total").record(span.batch().tokens() as usize);
    }
}

/// Registers both probes.
pub fn register() {
    register::probe("queue_length", QueueLength);
    register::probe("steps", Steps);
}

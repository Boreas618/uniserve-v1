//! The base's step probes: built in and always attached, to interface
//! functions alone, which the base observes by reading its clock, so nothing is rewritten and no
//! graph changes.
//!
//! The metrics take vLLM's names (`vllm/v1/metrics/loggers.py`, without the `vllm:` prefix):
//!
//! | Probe | Function | Metric | Type | Observation |
//! | --- | --- | --- | --- | --- |
//! | `steps` | `Runner::run` | `iteration_tokens_total` | histogram | The tokens of each batch a step ran |
//!
//! A deployment's package registered at `steps` covers the built-in one, as at every key.
//!
//! vLLM's queue gauges, `num_requests_running` and `num_requests_waiting`, are no step's
//! observation: the daemon sets them from each scheduler's report, which leaves every report
//! period whether or not a step ran, so an idle scheduler reads none running.

use hlse::prelude::*;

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

/// Registers the step probe (`steps`).
pub fn register() {
    register::protocol::probe("steps", Steps);
}

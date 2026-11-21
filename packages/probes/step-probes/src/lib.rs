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

#[cfg(test)]
mod tests {
    use registry::{Budget, Closed, Kind, Runtime, Sample, Unread};
    use evoserve::probe::Function;
    use evoserve::request::{Request, RequestId};
    use evoserve::schedule::{Batch, Group, Queue, Work};
    use evoserve::time::Instant;

    fn runtime() -> Runtime {
        let functions = [
            Function::new("Schedule::pick", false),
            Function::new("Runner::run", false),
        ];
        Runtime::new(
            registry::tree_builtins().expect("the built-in packages build"),
            None,
            &functions,
            Box::new(Unread),
            Budget::MODEL,
        )
        .expect("the probes attach")
    }

    fn sample(kind: Kind, name: &str, value: f64) -> Sample {
        Sample {
            kind,
            name: name.to_owned(),
            labels: Vec::new(),
            value,
        }
    }

    #[test]
    fn a_pick_states_the_running_and_waiting_requests() {
        let mut probes = runtime();
        let request = |id| Request::new(RequestId(id), None);
        let mut pick = Closed::new(Function::new("Schedule::pick", false), 0, 1_000, 3);
        pick.queue = Some(Queue::new(
            vec![request(1)],
            vec![request(2), request(3)],
            vec![Group::new(0, 4096, Vec::new())],
            Instant::from_nanos(0),
        ));
        probes.close(pick).expect("closes");

        assert_eq!(
            probes.take(),
            [
                sample(Kind::Gauge, "num_requests_running", 1.0),
                sample(Kind::Gauge, "num_requests_waiting", 2.0),
            ]
        );
    }

    #[test]
    fn a_run_states_its_batch_s_tokens() {
        let mut probes = runtime();
        let work = |request, tokens| Work {
            request: RequestId(request),
            tokens,
        };
        let mut run = Closed::new(Function::new("Runner::run", false), 0, 5_000_000, 3);
        run.batch = Some(Batch::computed(0, vec![work(1, 1), work(2, 512)], 512));
        probes.close(run).expect("closes");

        assert_eq!(
            probes.take(),
            [sample(Kind::Histogram, "iteration_tokens_total", 513.0)]
        );
    }
}

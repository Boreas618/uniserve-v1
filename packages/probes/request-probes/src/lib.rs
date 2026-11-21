//! The base's request probes: built in and always attached, to the
//! handler's `respond` alone, an interface function the base observes by reading its clock, so
//! nothing is rewritten and no graph changes.
//!
//! The base closes a span of `Handler::respond` each time it writes a request's output: once for
//! every update of tokens (`span.tokens()` holds them) and once when the request ends, with
//! nothing pending. The metrics take vLLM's names (`vllm/v1/metrics/loggers.py`, without the
//! `vllm:` prefix):
//!
//! | Probe | Metric | Type | Observation |
//! | --- | --- | --- | --- |
//! | `latency` | `time_to_first_token_seconds` | histogram | The first tokens' write since the request arrived |
//! | `latency` | `inter_token_latency_seconds` | histogram | Every later write of tokens since the write before it |
//! | `requests` | `e2e_request_latency_seconds` | histogram | The request's end since it arrived |
//! | `requests` | `request_queue_time_seconds` | histogram | Its admission since it arrived |
//! | `requests` | `request_inference_time_seconds` | histogram | Its end since its admission |
//! | `requests` | `request_prompt_tokens`, `request_generation_tokens` | histogram | Its prompt's and its generated tokens |
//! | `requests` | `prompt_tokens_total`, `generation_tokens_total` | counter | The same, summed |
//! | `requests` | `request_success_total` | counter | One per request that ended |
//!
//! A deployment's package registered at `latency` or `requests` covers the built-in one, as at
//! every key.

use evoserve::prelude::*;

/// Time to first token and inter-token latency.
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

        // The write whose tokens are the request's first is measured from its arrival; every
        // later one from the write before it.
        let (name, since) = match request.generated() == tokens {
            true => ("time_to_first_token_seconds", request.arrived_at()),
            false => ("inter_token_latency_seconds", request.emitted_at()),
        };
        histogram!(name).record(span.end() - since);
    }
}

/// A request's times and tokens, once it ended.
pub struct Requests;

impl Probe for Requests {
    fn enabled(&self, function: &Function) -> bool {
        function.is("Handler::respond")
    }

    fn on_close(&mut self, span: &Span) {
        let request = span.request();
        if request.pending() > 0 || !span.tokens().is_empty() {
            return;
        }
        let (arrived, admitted, ended) = (request.arrived_at(), request.admitted_at(), span.end());

        histogram!("e2e_request_latency_seconds").record(ended - arrived);
        histogram!("request_queue_time_seconds").record(admitted - arrived);
        histogram!("request_inference_time_seconds").record(ended - admitted);
        histogram!("request_prompt_tokens").record(request.prompt() as usize);
        histogram!("request_generation_tokens").record(request.generated() as usize);
        counter!("prompt_tokens_total").increment(u64::from(request.prompt()));
        counter!("generation_tokens_total").increment(u64::from(request.generated()));
        counter!("request_success_total").increment(1);
    }
}

/// Registers both probes.
pub fn register() {
    register::probe("latency", Latency);
    register::probe("requests", Requests);
}

#[cfg(test)]
mod tests {
    use registry::{Budget, Closed, Kind, Record, Runtime, Sample, Unread};
    use evoserve::probe::Function;

    const MS: u64 = 1_000_000;

    fn runtime() -> Runtime {
        let respond = [Function::new("Handler::respond", false)];
        Runtime::new(
            registry::tree_builtins().expect("the built-in packages build"),
            None,
            &respond,
            Box::new(Unread),
            Budget::MODEL,
        )
        .expect("the probes attach")
    }

    /// A write of `tokens` at `at` ms of a request that arrived at 0, was admitted at 5 ms,
    /// last emitted at `emitted` ms and has generated `generated` tokens with `pending` waiting.
    fn respond(at: u64, tokens: Vec<u32>, emitted: u64, generated: u32, pending: u32) -> Closed {
        let mut closed = Closed::new(
            Function::new("Handler::respond", false),
            at * MS,
            at * MS,
            0,
        );
        closed.request = Some(7);
        closed.tokens = tokens;
        closed.records = vec![Record {
            id: 7,
            arrived_at: 0,
            admitted_at: 5 * MS,
            emitted_at: emitted * MS,
            prompt: 12,
            generated,
            pending,
            ..Record::default()
        }];
        closed
    }

    fn histogram(name: &str, value: f64) -> Sample {
        Sample {
            kind: Kind::Histogram,
            name: name.to_owned(),
            labels: Vec::new(),
            value,
        }
    }

    fn counter(name: &str, value: f64) -> Sample {
        Sample {
            kind: Kind::Counter,
            ..histogram(name, value)
        }
    }

    #[test]
    fn the_first_write_is_the_time_to_first_token_and_later_ones_the_gaps() {
        let mut probes = runtime();
        probes.close(respond(40, vec![1], 0, 1, 9)).expect("closes");
        probes
            .close(respond(50, vec![2, 3], 40, 3, 7))
            .expect("closes");

        assert_eq!(
            probes.take(),
            [
                histogram("time_to_first_token_seconds", 0.040),
                histogram("inter_token_latency_seconds", 0.010),
            ]
        );
    }

    #[test]
    fn a_request_s_end_states_its_times_and_tokens() {
        let mut probes = runtime();
        probes
            .close(respond(90, Vec::new(), 80, 4, 0))
            .expect("closes");

        assert_eq!(
            probes.take(),
            [
                histogram("e2e_request_latency_seconds", 0.090),
                histogram("request_queue_time_seconds", 0.005),
                histogram("request_inference_time_seconds", 0.085),
                histogram("request_prompt_tokens", 12.0),
                histogram("request_generation_tokens", 4.0),
                counter("prompt_tokens_total", 12.0),
                counter("generation_tokens_total", 4.0),
                counter("request_success_total", 1.0),
            ]
        );
    }
}

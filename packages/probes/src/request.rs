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
//! | `requests` | `request_success_total` | counter | One per request that ended |
//!
//! vLLM's token counters, `prompt_tokens_total` and `generation_tokens_total`, advance with every
//! engine step, not at a request's end: the base's schedulers count them as they commit tokens.
//!
//! A deployment's package registered at `latency` or `requests` covers the built-in one, as at
//! every key.

use hlse::prelude::*;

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
        // later one from the write before it. Guard against an unset timestamp (`0`) when the
        // request carries a non-zero arrival instant so histograms are never polluted with epoch
        // uptime.
        let arrived = request.arrived_at();
        let (name, since) = match request.generated() == tokens {
            true => ("time_to_first_token_seconds", arrived),
            false => ("inter_token_latency_seconds", request.emitted_at()),
        };
        if since.as_nanos() == 0 && arrived.as_nanos() > 0 {
            return;
        }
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
        histogram!("request_prompt_tokens").record(request.prompt() as usize);
        histogram!("request_generation_tokens").record(request.generated() as usize);

        // An unadmitted request (failed, rejected, or cancelled while queued) reports
        // `admitted_at == 0` while `arrived_at > 0`. Skip queue/inference latency and
        // `request_success_total` so unadmitted failures neither skew histograms with epoch uptime
        // nor inflate success counts.
        let was_admitted =
            admitted >= arrived && (admitted.as_nanos() > 0 || arrived.as_nanos() == 0);
        if was_admitted {
            histogram!("request_queue_time_seconds").record(admitted - arrived);
            histogram!("request_inference_time_seconds").record(ended - admitted);
            counter!("request_success_total").increment(1);
        }
    }
}

/// Registers both probes (`latency` and `requests`).
pub fn register() {
    register::protocol::probe("latency", Latency);
    register::protocol::probe("requests", Requests);
}
